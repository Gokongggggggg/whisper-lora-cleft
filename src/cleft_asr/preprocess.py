"""Silence trimming and clean-baseline (B0) subset construction."""

import random
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import PROJECT_ROOT
from .data import load_split_manifest


def trim_silence(source_path, destination_path, top_db, pad_ms):
    audio, sample_rate = sf.read(str(source_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    frame_samples = int(0.025 * sample_rate)
    frame_count = len(audio) // frame_samples
    frames = audio[: frame_count * frame_samples].reshape(frame_count, frame_samples)
    rms_values = np.sqrt((frames**2).mean(axis=1)) + 1e-10
    db_values = 20 * np.log10(rms_values)
    threshold = db_values.max() - top_db
    active_frames = np.where(db_values >= threshold)[0]
    if len(active_frames) == 0:
        trimmed = audio
    else:
        pad_samples = int(pad_ms / 1000 * sample_rate)
        start = max(0, active_frames[0] * frame_samples - pad_samples)
        end = min(len(audio), (active_frames[-1] + 1) * frame_samples + pad_samples)
        trimmed = audio[start:end]
    Path(destination_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(destination_path), trimmed, sample_rate)
    return len(audio) / sample_rate, len(trimmed) / sample_rate


def process_cleft_split(config, split):
    manifest = load_split_manifest(config)
    excluded_types = set(config["split"]["excluded_prompt_types"])
    processed_root = PROJECT_ROOT / config["paths"]["processed"] / "cleft" / split
    top_db = config["preprocessing"]["trim_top_db"]
    pad_ms = config["preprocessing"]["trim_pad_ms"]
    log_entries = []
    for utterance in manifest["splits"][split]:
        if utterance["prompt_type"] in excluded_types:
            continue
        source_path = PROJECT_ROOT / utterance["wav"]
        destination_path = processed_root / f"{utterance['id']}.wav"
        original_seconds, trimmed_seconds = trim_silence(
            source_path, destination_path, top_db, pad_ms
        )
        log_entries.append(
            {
                "id": utterance["id"],
                "split": split,
                "orig_sec": round(original_seconds, 2),
                "trimmed_sec": round(trimmed_seconds, 2),
                "out": str(destination_path.relative_to(PROJECT_ROOT)).replace(
                    "\\", "/"
                ),
            }
        )
    return log_entries


def process_all_cleft_splits(config):
    all_entries = []
    for split in ["train", "val", "test"]:
        all_entries.extend(process_cleft_split(config, split))
    return all_entries


def collect_librispeech_items(config):
    libri_root = PROJECT_ROOT / config["paths"]["librispeech"]
    items = []
    speaker_dirs = sorted(libri_root.iterdir())
    for speaker_dir in speaker_dirs:
        if not speaker_dir.is_dir():
            continue
        chapter_dirs = sorted(speaker_dir.iterdir())
        for chapter_dir in chapter_dirs:
            transcript_files = sorted(chapter_dir.glob("*.trans.txt"))
            for transcript_file in transcript_files:
                with open(transcript_file, "r", encoding="utf-8") as handle:
                    lines = handle.read().splitlines()
                for line in lines:
                    utterance_id, text = line.split(" ", 1)
                    flac_path = chapter_dir / f"{utterance_id}.flac"
                    if flac_path.exists():
                        items.append(
                            {
                                "speaker": speaker_dir.name,
                                "id": utterance_id,
                                "text": text.strip(),
                                "flac": str(flac_path),
                            }
                        )
    return items


def build_b0_subset(config):
    seed = config["seed"]
    word_budget = config["b0"]["word_budget"]
    random.seed(seed)
    items = collect_librispeech_items(config)
    random.shuffle(items)
    chosen = []
    total_words = 0
    processed_root = PROJECT_ROOT / config["paths"]["processed"] / "librispeech"
    top_db = config["preprocessing"]["trim_top_db"]
    pad_ms = config["preprocessing"]["trim_pad_ms"]
    for item in items:
        if total_words >= word_budget:
            break
        word_count = len(item["text"].split())
        destination_path = processed_root / f"{item['id']}.wav"
        original_seconds, trimmed_seconds = trim_silence(
            Path(item["flac"]), destination_path, top_db, pad_ms
        )
        chosen.append(
            {
                "id": item["id"],
                "speaker": item["speaker"],
                "prompt": item["text"],
                "n_words": word_count,
                "orig_sec": round(original_seconds, 2),
                "trimmed_sec": round(trimmed_seconds, 2),
                "wav": str(destination_path.relative_to(PROJECT_ROOT)).replace(
                    "\\", "/"
                ),
            }
        )
        total_words += word_count
    return chosen
