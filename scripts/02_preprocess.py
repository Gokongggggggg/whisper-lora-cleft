"""Stage 02 — silence trimming, B0 clean-baseline subset, Drive pack (data + trained model)."""

import argparse
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cleft_asr import preprocess
from cleft_asr.config import PROJECT_ROOT, load_config


def run_trim(config):
    entries = preprocess.process_all_cleft_splits(config)
    audit_dir = PROJECT_ROOT / config["paths"]["reports_data_audit"]
    with open(audit_dir / "preprocess_log.json", "w", encoding="utf-8") as handle:
        json.dump(entries, handle, indent=1)
    total_original = 0.0
    total_trimmed = 0.0
    for entry in entries:
        total_original += entry["orig_sec"]
        total_trimmed += entry["trimmed_sec"]
    removed_percent = (
        100 * (1 - total_trimmed / total_original) if total_original else 0
    )
    print(
        f"trimmed {len(entries)} wavs: {total_original / 60:.1f} min -> {total_trimmed / 60:.1f} min ({removed_percent:.0f}% silence removed)"
    )


def run_b0(config):
    entries = preprocess.build_b0_subset(config)
    audit_dir = PROJECT_ROOT / config["paths"]["reports_data_audit"]
    with open(audit_dir / "b0_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(entries, handle, indent=1)
    total_words = 0
    total_seconds = 0.0
    speakers = set()
    for entry in entries:
        total_words += entry["n_words"]
        total_seconds += entry["trimmed_sec"]
        speakers.add(entry["speaker"])
    print(
        f"B0 set: {len(entries)} utts, {total_words} words, {total_seconds / 60:.1f} min, {len(speakers)} speakers"
    )


def run_pack(config):
    pack_path = PROJECT_ROOT / config["paths"]["drive_pack"]
    counts = {"raw": 0, "processed": 0, "model": 0, "other": 0}

    def add_tree(pack, source_dir, arcname_prefix, counter_key, extensions=None):
        source_path = PROJECT_ROOT / source_dir
        if not source_path.exists():
            return
        for file_path in sorted(source_path.rglob("*")):
            if not file_path.is_file():
                continue
            if extensions is not None and file_path.suffix.lower() not in extensions:
                continue
            pack.write(
                file_path,
                f"{arcname_prefix}/{file_path.relative_to(source_path).as_posix()}",
            )
            counts[counter_key] += 1

    with zipfile.ZipFile(pack_path, "w", zipfile.ZIP_DEFLATED) as pack:
        add_tree(
            pack,
            config["paths"]["raw_cleft"],
            "data/core-cleft/core",
            "raw",
            {".wav", ".txt"},
        )
        add_tree(pack, config["paths"]["raw_labels"], "data/labels-cleft", "raw")
        add_tree(
            pack, "data/processed/cleft", "data/processed/cleft", "processed", {".wav"}
        )
        add_tree(
            pack,
            "data/processed/librispeech",
            "data/processed/librispeech",
            "processed",
            {".wav"},
        )
        add_tree(
            pack,
            config["paths"]["adapter_out"],
            config["paths"]["adapter_out"],
            "model",
        )
        merged_dir = config["paths"]["merged_model"]
        add_tree(pack, merged_dir, merged_dir, "model")
        audit_dir = config["paths"]["reports_data_audit"]
        for report_file in [
            "split_manifest.json",
            "quality_flags.json",
            "b0_manifest.json",
        ]:
            source_file = PROJECT_ROOT / audit_dir / report_file
            if source_file.exists():
                pack.write(source_file, f"{audit_dir}/{report_file}")
                counts["other"] += 1
    size_mb = pack_path.stat().st_size / 1e6
    print(
        f"{pack_path.name}: raw={counts['raw']} processed={counts['processed']} "
        f"model={counts['model']} manifests={counts['other']} — {size_mb:.1f} MB"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--step", choices=["trim", "b0", "pack", "all"], default="all")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.step in ("trim", "all"):
        run_trim(config)
    if args.step in ("b0", "all"):
        run_b0(config)
    if args.step in ("pack",):
        run_pack(config)


if __name__ == "__main__":
    main()
