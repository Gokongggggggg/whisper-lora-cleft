"""Stage 02 — silence trimming, B0 clean-baseline subset, Drive pack (data + trained model)."""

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


def run_pack(config):
    manifest = data.load_split_manifest(config)
    pack_path = PROJECT_ROOT / config["paths"]["drive_pack"]
    wav_count = 0
    with zipfile.ZipFile(pack_path, "w", zipfile.ZIP_DEFLATED) as pack:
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
                    pack.write(
                        wav_path, f"data/processed/cleft/{split}/{utterance['id']}.wav"
                    )
                    wav_count += 1
        adapter_dir = PROJECT_ROOT / config["paths"]["adapter_out"]
        model_files = sorted(adapter_dir.rglob("*"))
        model_count = 0
        for model_file in model_files:
            if model_file.is_file():
                pack.write(model_file, model_file.relative_to(PROJECT_ROOT).as_posix())
                model_count += 1
        audit_dir = config["paths"]["reports_data_audit"]
        for report_file in ["split_manifest.json", "quality_flags.json"]:
            pack.write(
                PROJECT_ROOT / audit_dir / report_file, f"{audit_dir}/{report_file}"
            )
    size_mb = pack_path.stat().st_size / 1e6
    print(
        f"{pack_path.name}: {wav_count} wavs (data) + {model_count} model files (adapter LoRA hasil training) + manifests, {size_mb:.1f} MB"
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
