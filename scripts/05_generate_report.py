"""Stage 05 — error analysis (E1 vs E2) and FINAL_REPORT.md generation."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cleft_asr import analysis
from cleft_asr.config import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--step", choices=["errors", "report", "all"], default="all")
    parser.add_argument("--e1", default=None)
    parser.add_argument("--e2", default=None)
    parser.add_argument("--nw1", default=None)
    parser.add_argument("--nw2", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.step in ("errors", "all"):
        analysis.run_error_analysis(
            config,
            e1_path=args.e1,
            e2_path=args.e2,
            nw1_path=args.nw1,
            nw2_path=args.nw2,
        )
    if args.step in ("report", "all"):
        analysis.generate_final_report(config)


if __name__ == "__main__":
    main()
