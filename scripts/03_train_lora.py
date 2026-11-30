"""Stage 03 — LoRA fine-tune Whisper on the cleft train split, then merge the best adapter."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cleft_asr import modeling
from cleft_asr.config import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--r", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--no-grad-checkpointing", action="store_true")
    parser.add_argument("--out", default=None)
    parser.add_argument("--skip-merge", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.epochs is not None:
        config["lora"]["epochs"] = args.epochs
    if args.r is not None:
        config["lora"]["r"] = args.r
    if args.lr is not None:
        config["lora"]["lr"] = args.lr

    if not args.merge_only:
        modeling.train_lora(
            config,
            output_dir=args.out,
            grad_checkpointing=not args.no_grad_checkpointing,
        )
    if args.merge_only or not args.skip_merge:
        adapter_dir = Path(args.out) / "adapter_best" if args.out else None
        modeling.merge_adapter(config, adapter_dir=adapter_dir)


if __name__ == "__main__":
    main()
