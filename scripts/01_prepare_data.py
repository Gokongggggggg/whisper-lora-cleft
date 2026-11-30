"""Stage 01 — dataset inventory, frozen split manifest, SNR quality audit."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cleft_asr import data
from cleft_asr.config import PROJECT_ROOT, load_config


def run_inventory(config):
    rows, problems = data.build_inventory(config)
    audit_dir = PROJECT_ROOT / config["paths"]["reports_data_audit"]
    data.write_inventory_csv(rows, audit_dir / "inventory.csv")
    total_primary_utts = 0
    total_primary_words = 0
    for row in rows:
        total_primary_utts += row["primary_utts"]
        total_primary_words += row["primary_words"]
    print(f"speakers: {len(rows)}")
    print(f"primary (A+C) utts: {total_primary_utts}  words: {total_primary_words}")
    for problem in problems:
        print("PROBLEM:", problem)
    if not problems:
        print("no missing/unreadable wavs")


def run_split(config):
    manifest = data.build_split_manifest(config)
    audit_dir = PROJECT_ROOT / config["paths"]["reports_data_audit"]
    with open(audit_dir / "split_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=1)
    for split in ["train", "val", "test"]:
        utterances = manifest["splits"][split]
        primary = []
        for utterance in utterances:
            if utterance["role"] == "primary":
                primary.append(utterance)
        primary_words = 0
        for utterance in primary:
            primary_words += utterance["n_words"]
        print(
            f"{split:>5}: speakers={len(manifest['speakers'][split]):>2} total_utts={len(utterances):>4} primary_words={primary_words:>5}"
        )
    print("manifest sha256:", manifest["sha256"][:16], "...")


def run_noise(config):
    rows = data.run_snr_audit(config)
    flags = data.build_quality_flags(config, rows)
    audit_dir = PROJECT_ROOT / config["paths"]["reports_data_audit"]
    with open(audit_dir / "snr_audit.json", "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=1)
    with open(audit_dir / "quality_flags.json", "w", encoding="utf-8") as handle:
        json.dump(flags, handle, indent=1)
    print(
        f"utts analyzed: {len(rows)}  flagged (<{flags['threshold_db']:g} dB): {flags['flagged_count']}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--step", choices=["inventory", "split", "noise", "all"], default="all"
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if args.step in ("inventory", "all"):
        run_inventory(config)
    if args.step in ("split", "all"):
        run_split(config)
    if args.step in ("noise", "all"):
        run_noise(config)


if __name__ == "__main__":
    main()
