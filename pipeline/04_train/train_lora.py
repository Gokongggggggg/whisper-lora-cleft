"""LoRA fine-tune Whisper small.en on cleft train split. Designed for Colab T4 (16GB), works on any CUDA GPU.

Data layout expected (see pipeline/02_preprocess/package_colab.py):
  data/processed/cleft/{train,val}/*.wav   (silence-trimmed, 22.05kHz)
  reports/split_manifest.json
  reports/quality_flags.json

Usage:
  python pipeline/04_train/train_lora.py [--r 16] [--lr 1e-4] [--epochs 6] [--base openai/whisper-small.en]
Outputs:
  models/lora_cleft/adapter_*  (best by val primary WER) + train_config.json + train_log.json
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoModelForSpeechSeq2Seq, AutoProcessor, get_linear_schedule_with_warmup)
from peft import LoraConfig, get_peft_model
import jiwer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from normalization import norm_text

ROOT = Path(__file__).resolve().parents[2]
TARGET_SR = 16000

# anti-hallucination decoding, identical to pipeline/common/eval_whisper.py (protocol v1.1)
GEN_KWARGS = {"no_repeat_ngram_size": 3, "repetition_penalty": 1.2, "max_new_tokens": 80}


class CleftDataset(Dataset):
    def __init__(self, items, processor):
        self.items = items
        self.processor = processor

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        x, sr = sf.read(str(ROOT / it["wav"]), dtype="float32")
        if sr != TARGET_SR:
            import librosa
            x = librosa.resample(x, orig_sr=sr, target_sr=TARGET_SR)
        feats = self.processor.feature_extractor(x, sampling_rate=TARGET_SR, return_tensors="pt")
        labels = self.processor.tokenizer(it["ref_norm"], return_tensors="pt").input_ids
        return {
            "input_features": feats.input_features[0],
            "labels": labels[0],
            "id": it["id"],
        }


def collate(batch):
    inp = torch.stack([b["input_features"] for b in batch])
    labs = torch.nn.utils.rnn.pad_sequence([b["labels"] for b in batch], batch_first=True,
                                           padding_value=-100)
    return {"input_features": inp, "labels": labs}


def load_items(split):
    manifest = json.loads((ROOT / "reports" / "split_manifest.json").read_text(encoding="utf-8"))
    flags = json.loads((ROOT / "reports" / "quality_flags.json").read_text(encoding="utf-8"))
    flagged = {f["id"] for f in flags["flagged_ids"]}
    items = []
    for u in manifest["splits"][split]:
        if u["role"] != "primary":          # train/eval on real words; nonwords secondary
            continue
        if u["id"] in flagged:
            continue
        items.append({"id": u["id"], "speaker": u["speaker"], "ref": u["prompt"],
                      "ref_norm": norm_text(u["prompt"]),
                      "wav": f"data/processed/cleft/{split}/{u['id']}.wav"})
    return items


@torch.no_grad()
def eval_wer(model, processor, items, device, max_items=None):
    from transformers import pipeline
    model.eval()
    asr = pipeline("automatic-speech-recognition", model=model, tokenizer=processor.tokenizer,
                   feature_extractor=processor.feature_extractor, torch_dtype=torch.float16, device=device)
    refs, hyps = [], []
    for it in items[:max_items] if max_items else items:
        out = asr(str(ROOT / it["wav"]), generate_kwargs=GEN_KWARGS)
        hyp = out["text"] if isinstance(out, dict) else out
        refs.append(it["ref_norm"])
        hyps.append(norm_text(hyp))
    wer = jiwer.wer(refs, hyps) * 100
    model.train()
    return round(wer, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="openai/whisper-small.en")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-grad-checkpointing", action="store_true",
                    help="disable gradient checkpointing (only if VRAM >= 12GB)")
    ap.add_argument("--out", default="models/lora_cleft")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = 0 if torch.cuda.is_available() else -1

    processor = AutoProcessor.from_pretrained(args.base)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.base, torch_dtype=torch.float16)
    lora_config = LoraConfig(
        r=args.r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "v_proj"],   # attention projections, encoder+decoder
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    if not args.no_grad_checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
    model.to(f"cuda:{device}" if device >= 0 else "cpu")
    model.config.use_cache = False

    train_items = load_items("train")
    val_items = load_items("val")
    print(f"train: {len(train_items)} utts | val: {len(val_items)} utts")

    train_ds = CleftDataset(train_items, processor)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)

    steps_per_epoch = max(1, len(train_dl) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, args.warmup_steps, total_steps)

    best_wer, log = float("inf"), []
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, run_loss = time.time(), 0.0
        opt.zero_grad()
        for step, batch in enumerate(train_dl):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            batch["input_features"] = batch["input_features"].to(torch.float16)
            out = model(**batch)
            (out.loss / args.grad_accum).backward()
            run_loss += out.loss.item()
            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
        val_wer = eval_wer(model, processor, val_items, model.device)
        entry = {"epoch": epoch, "train_loss": round(run_loss / max(1, len(train_dl)), 4),
                 "val_wer": val_wer, "epoch_sec": round(time.time() - t0, 1)}
        log.append(entry)
        print(f"epoch {epoch}: loss={entry['train_loss']} val_WER={val_wer}% ({entry['epoch_sec']}s)")
        if val_wer < best_wer:
            best_wer = val_wer
            model.save_pretrained(out_dir / "adapter_best")
            processor.save_pretrained(out_dir / "adapter_best")
            print(f"  -> saved best adapter (val WER {val_wer}%)")
        else:
            # early stopping: stop if no improvement for 2 consecutive epochs
            if len(log) >= 3 and log[-1]["val_wer"] >= log[-2]["val_wer"] >= log[-3]["val_wer"]:
                print("  -> early stop (no val improvement 2 epochs)")
                break

    (out_dir / "train_config.json").write_text(json.dumps(vars(args), indent=1))
    (out_dir / "train_log.json").write_text(json.dumps({"log": log, "best_val_wer": best_wer}, indent=1))
    print(f"done. best val WER = {best_wer}% -> {out_dir/'adapter_best'}")


if __name__ == "__main__":
    main()
