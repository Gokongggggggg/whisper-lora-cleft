"""Whisper model loading, LoRA adapter setup, training loop, and adapter merging."""

import json
import random
import time
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    get_linear_schedule_with_warmup,
)

from .config import PROJECT_ROOT, generation_kwargs
from .data import collect_training_items
from .normalization import norm_text


class CleftUtteranceDataset(Dataset):
    def __init__(self, items, processor, target_sample_rate):
        self.items = items
        self.processor = processor
        self.target_sample_rate = target_sample_rate

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        audio, sample_rate = sf.read(str(PROJECT_ROOT / item["wav"]), dtype="float32")
        if sample_rate != self.target_sample_rate:
            import librosa

            audio = librosa.resample(
                audio, orig_sr=sample_rate, target_sr=self.target_sample_rate
            )
        features = self.processor.feature_extractor(
            audio, sampling_rate=self.target_sample_rate, return_tensors="pt"
        )
        labels = self.processor.tokenizer(
            item["ref_norm"], return_tensors="pt"
        ).input_ids
        return {
            "input_features": features.input_features[0],
            "labels": labels[0],
            "id": item["id"],
        }


def collate_batch(batch):
    input_features = torch.stack([example["input_features"] for example in batch])
    labels = torch.nn.utils.rnn.pad_sequence(
        [example["labels"] for example in batch], batch_first=True, padding_value=-100
    )
    return {"input_features": input_features, "labels": labels}


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_base_model(model_name):
    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_name, torch_dtype=torch.float16
    )
    return model, processor


def attach_lora(model, lora_config_values):
    lora_config = LoraConfig(
        r=lora_config_values["r"],
        lora_alpha=lora_config_values["lora_alpha"],
        lora_dropout=lora_config_values["lora_dropout"],
        target_modules=list(lora_config_values["target_modules"]),
        bias=lora_config_values["bias"],
    )
    return get_peft_model(model, lora_config)


@torch.no_grad()
def evaluate_val_wer(model, processor, items, device, gen_kwargs):
    from transformers import pipeline as hf_pipeline

    model.eval()
    asr = hf_pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=torch.float16,
        device=device,
    )
    references = []
    hypotheses = []
    for item in items:
        output = asr(str(PROJECT_ROOT / item["wav"]), generate_kwargs=gen_kwargs)
        hypothesis = output["text"] if isinstance(output, dict) else output
        references.append(item["ref_norm"])
        hypotheses.append(norm_text(hypothesis))
    wer_percent = jiwer.wer(references, hypotheses) * 100
    model.train()
    return round(wer_percent, 2)


def train_lora(config, output_dir=None, grad_checkpointing=True):
    lora_values = config["lora"]
    preprocessing = config["preprocessing"]
    seed = config["seed"]
    set_all_seeds(seed)
    device_index = 0 if torch.cuda.is_available() else -1

    model, processor = load_base_model(config["base_model"])
    model = attach_lora(model, lora_values)
    model.print_trainable_parameters()
    if grad_checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
    model.to(f"cuda:{device_index}" if device_index >= 0 else "cpu")
    model.config.use_cache = False

    train_items = collect_training_items(config, "train")
    val_items = collect_training_items(config, "val")
    print(f"train: {len(train_items)} utts | val: {len(val_items)} utts")

    train_dataset = CleftUtteranceDataset(
        train_items, processor, preprocessing["sample_rate"]
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=lora_values["batch_size"],
        shuffle=True,
        collate_fn=collate_batch,
    )

    steps_per_epoch = max(1, len(train_loader) // lora_values["grad_accum"])
    total_steps = steps_per_epoch * lora_values["epochs"]
    trainable_parameters = []
    for parameter in model.parameters():
        if parameter.requires_grad:
            trainable_parameters.append(parameter)
    optimizer = torch.optim.AdamW(trainable_parameters, lr=lora_values["lr"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer, lora_values["warmup_steps"], total_steps
    )

    out_dir = (
        Path(output_dir)
        if output_dir
        else PROJECT_ROOT / config["paths"]["adapter_out"]
    )
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    gen_kwargs = generation_kwargs(config)
    best_wer = float("inf")
    training_log = []

    for epoch in range(1, lora_values["epochs"] + 1):
        model.train()
        epoch_start = time.time()
        running_loss = 0.0
        optimizer.zero_grad()
        for step, batch in enumerate(train_loader):
            batch = {key: value.to(model.device) for key, value in batch.items()}
            batch["input_features"] = batch["input_features"].to(torch.float16)
            output = model(**batch)
            (output.loss / lora_values["grad_accum"]).backward()
            running_loss += output.loss.item()
            if (step + 1) % lora_values["grad_accum"] == 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), lora_values["grad_clip"]
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
        val_wer = evaluate_val_wer(
            model, processor, val_items, model.device, gen_kwargs
        )
        entry = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, len(train_loader)), 4),
            "val_wer": val_wer,
            "epoch_sec": round(time.time() - epoch_start, 1),
        }
        training_log.append(entry)
        print(
            f"epoch {epoch}: loss={entry['train_loss']} val_WER={val_wer}% ({entry['epoch_sec']}s)"
        )
        if val_wer < best_wer:
            best_wer = val_wer
            model.save_pretrained(out_dir / "adapter_best")
            processor.save_pretrained(out_dir / "adapter_best")
            print(f"  -> saved best adapter (val WER {val_wer}%)")
        else:
            patience = lora_values["early_stop_patience"]
            if len(training_log) >= patience + 1:
                window = training_log[-(patience + 1) :]
                non_improving = True
                for i in range(1, len(window)):
                    if window[i]["val_wer"] < window[i - 1]["val_wer"]:
                        non_improving = False
                if non_improving:
                    print(f"  -> early stop (no val improvement {patience} epochs)")
                    break

    with open(out_dir / "train_config.json", "w", encoding="utf-8") as handle:
        json.dump(
            {"lora": lora_values, "seed": seed, "base_model": config["base_model"]},
            handle,
            indent=1,
        )
    with open(out_dir / "train_log.json", "w", encoding="utf-8") as handle:
        json.dump({"log": training_log, "best_val_wer": best_wer}, handle, indent=1)
    print(f"done. best val WER = {best_wer}% -> {out_dir / 'adapter_best'}")
    return best_wer


def merge_adapter(config, adapter_dir=None, output_dir=None):
    adapter_path = (
        Path(adapter_dir)
        if adapter_dir
        else PROJECT_ROOT / config["paths"]["adapter_out"] / "adapter_best"
    )
    out_path = (
        Path(output_dir)
        if output_dir
        else PROJECT_ROOT / config["paths"]["merged_model"]
    )
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    base_model, processor = load_base_model(config["base_model"])
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_path))
    merged_model = peft_model.merge_and_unload()
    merged_model.save_pretrained(out_path)
    processor.save_pretrained(out_path)
    print(f"merged model saved -> {out_path}")
    return out_path
