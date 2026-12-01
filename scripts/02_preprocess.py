"""Stage 02 — silence trimming, B0 clean-baseline subset, Colab bundle."""

import argparse
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cleft_asr import data, preprocess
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


def run_bundle(config):
    manifest = data.load_split_manifest(config)
    bundle_path = PROJECT_ROOT / config["paths"]["colab_bundle"]
    wav_count = 0
    with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_STORED) as bundle:
        for split in ["train", "val", "test"]:
            for utterance in manifest["splits"][split]:
                if utterance["role"] not in ("primary", "nonword"):
                    continue
                wav_path = (
                    PROJECT_ROOT
                    / "data"
                    / "processed"
                    / "cleft"
                    / split
                    / f"{utterance['id']}.wav"
                )
                if wav_path.exists():
                    bundle.write(
                        wav_path, f"data/processed/cleft/{split}/{utterance['id']}.wav"
                    )
                    wav_count += 1
        audit_dir = config["paths"]["reports_data_audit"]
        for report_file in ["split_manifest.json", "quality_flags.json"]:
            bundle.write(
                PROJECT_ROOT / audit_dir / report_file, f"{audit_dir}/{report_file}"
            )
        bundle.write(PROJECT_ROOT / "configs" / "default.yaml", "configs/default.yaml")
        source_files = sorted((PROJECT_ROOT / "src" / "cleft_asr").glob("*.py"))
        for source_file in source_files:
            bundle.write(source_file, f"src/cleft_asr/{source_file.name}")
        script_files = sorted((PROJECT_ROOT / "scripts").glob("*.py"))
        for script_file in script_files:
            bundle.write(script_file, f"scripts/{script_file.name}")
    size_mb = bundle_path.stat().st_size / 1e6
    print(
        f"colab_bundle.zip: {wav_count} wavs + manifests + src + scripts, {size_mb:.1f} MB"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--step", choices=["trim", "b0", "bundle", "all"], default="all"
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if args.step in ("trim", "all"):
        run_trim(config)
    if args.step in ("b0", "all"):
        run_b0(config)
    if args.step in ("bundle",):
        run_bundle(config)


if __name__ == "__main__":
    main()
