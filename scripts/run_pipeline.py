"""Pipeline orchestrator — runs stage scripts 01..05 in order, skipping stages whose outputs exist.

Usage:
  python scripts/run_pipeline.py               # all stages (idempotent)
  python scripts/run_pipeline.py --list        # stage status
  python scripts/run_pipeline.py --from train  # resume from a stage
  python scripts/run_pipeline.py --only eval_e2
  python scripts/run_pipeline.py --force       # rerun everything
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

STAGES = [
    (
        "data",
        [
            ["scripts/01_prepare_data.py", "--step", "all"],
        ],
    ),
    (
        "preprocess",
        [
            ["scripts/02_preprocess.py", "--step", "trim"],
            ["scripts/02_preprocess.py", "--step", "b0"],
        ],
    ),
    (
        "eval_base",
        [
            ["scripts/04_evaluate.py", "--mode", "b0"],
            ["scripts/04_evaluate.py", "--mode", "e1"],
            ["scripts/04_evaluate.py", "--mode", "e1-nonword"],
        ],
    ),
    (
        "train",
        [
            ["scripts/03_train_lora.py"],
        ],
    ),
    (
        "eval_e2",
        [
            ["scripts/04_evaluate.py", "--mode", "e2"],
            ["scripts/04_evaluate.py", "--mode", "e2-nonword"],
        ],
    ),
    (
        "report",
        [
            ["scripts/05_generate_report.py", "--step", "all"],
        ],
    ),
]

DONE_MARKERS = {
    "data": [
        "reports/data_audit/split_manifest.json",
        "reports/data_audit/quality_flags.json",
        "reports/data_audit/snr_audit.json",
        "reports/data_audit/inventory.csv",
    ],
    "preprocess": [
        "reports/data_audit/preprocess_log.json",
        "reports/data_audit/b0_manifest.json",
    ],
    "eval_base": [
        "reports/metrics/eval_b0_small.en.json",
        "reports/metrics/eval_e1_small.en.json",
        "reports/metrics/eval_e1-nonword_small.en.json",
    ],
    "train": [
        "models/lora_cleft/adapter_best/adapter_model.safetensors",
        "models/whisper-small.en-cleft-lora/model.safetensors",
    ],
    "eval_e2": [
        "reports/metrics/eval_e1_lora.json",
        "reports/metrics/eval_e1-nonword_lora.json",
    ],
    "report": [
        "reports/summary/M4_error_analysis.md",
        "reports/summary/FINAL_REPORT.md",
    ],
}


def stage_done(name):
    markers = DONE_MARKERS.get(name, [])
    for marker in markers:
        if not (ROOT / marker).exists():
            return False
    return True


def run_stage(name, commands):
    print(f"\n{'=' * 60}\nSTAGE: {name}\n{'=' * 60}")
    for command in commands:
        print(f"\n$ python {' '.join(command)}")
        result = subprocess.run([PY, *command], cwd=ROOT, check=False)
        if result.returncode != 0:
            print(
                f"\n!! stage '{name}' FAILED at: python {' '.join(command)} (exit {result.returncode})"
            )
            sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    stage_names = []
    for name, _ in STAGES:
        stage_names.append(name)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--from", dest="start", choices=stage_names)
    parser.add_argument("--only", choices=stage_names)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.list:
        index = 1
        for name, commands in STAGES:
            status = "done" if stage_done(name) else "pending"
            print(f"{index}. {name:<12} [{status}]  ({len(commands)} steps)")
            index += 1
        return

    if args.only:
        selected = [args.only]
    elif args.start:
        selected = stage_names[stage_names.index(args.start) :]
    else:
        selected = stage_names

    for name, commands in STAGES:
        if name not in selected:
            continue
        if not args.force and stage_done(name):
            print(f"[skip] stage '{name}' — outputs exist (use --force to rerun)")
            continue
        run_stage(name, commands)

    print("\nPIPELINE DONE. Results: reports/summary/FINAL_REPORT.md")


if __name__ == "__main__":
    main()
