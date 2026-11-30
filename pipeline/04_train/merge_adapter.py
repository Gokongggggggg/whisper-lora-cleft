"""Merge LoRA adapter into base model -> standalone model dir for E2 eval.
Usage: python pipeline/04_train/merge_adapter.py --base openai/whisper-small.en --adapter models/lora_cleft/adapter_best --out models/whisper-small.en-cleft-lora
"""
import argparse
from pathlib import Path

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from peft import PeftModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="openai/whisper-small.en")
    ap.add_argument("--adapter", default="models/lora_cleft/adapter_best")
    ap.add_argument("--out", default="models/whisper-small.en-cleft-lora")
    args = ap.parse_args()

    base = AutoModelForSpeechSeq2Seq.from_pretrained(args.base, torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(base, args.adapter)
    model = model.merge_and_unload()
    out = Path(args.out)
    model.save_pretrained(out)
    AutoProcessor.from_pretrained(args.base).save_pretrained(out)
    print(f"merged model saved -> {out}")


if __name__ == "__main__":
    main()
