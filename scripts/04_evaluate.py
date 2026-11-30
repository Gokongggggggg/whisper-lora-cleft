"""Stage 04 — run evaluation for any condition: b0, e1, e1-nonword, e2, e2-nonword."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cleft_asr import evaluate
from cleft_asr.config import load_config

ALL_MODES = ["b0", "e1", "e1-nonword", "e2", "e2-nonword"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--mode", choices=ALL_MODES + ["all"], default="all")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument(
        "--out", default=None, help="custom output JSON path (single mode only)"
    )
    args = parser.parse_args()

    config = load_config(args.config)
    modes = ALL_MODES if args.mode == "all" else [args.mode]
    for mode in modes:
        output_path = Path(args.out) if (args.out and len(modes) == 1) else None
        evaluate.run_evaluation(
            config,
            mode,
            model_path=args.model_path,
            tag=args.tag,
            output_path=output_path,
        )


if __name__ == "__main__":
    main()
