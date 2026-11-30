"""Dataset inventory, frozen split loading, and SNR quality filtering."""

import contextlib
import csv
import json
import wave
from collections import defaultdict
from pathlib import Path

from .config import PROJECT_ROOT

SPEAKER_METADATA = {
    "01M": ("M", 10.42, "BCLP", "no"),
    "03F": ("F", 5.83, "UCLP", "no"),
    "05M": ("M", 10.75, "UCLP", "no"),
    "06M": ("M", 9.75, "UCLP", "no"),
    "07M": ("M", 9.75, "UCLP", "no"),
    "09M": ("M", 9.33, "UCLP", "yes"),
    "11M": ("M", 4.42, "CP", "no"),
    "12F": ("F", 5.42, "CP", "yes"),
    "14F": ("F", 5.33, "BCLP", "no"),
    "15F": ("F", 4.75, "UCLP", "yes"),
    "16M": ("M", 9.33, "UCLP", "no"),
    "17F": ("F", 4.42, "BCLP", "no"),
    "18F": ("F", 5.25, "UCLP", "no"),
    "19F": ("F", 3.58, "CP", "yes"),
    "20F": ("F", 7.75, "CP", "no"),
    "21M": ("M", 9.5, "CP", "no"),
    "24M": ("M", 6.33, "CP", "yes"),
    "25M": ("M", 4.33, "CP", "no"),
    "26M": ("M", 4.67, "BCLP", "no"),
    "28F": ("F", 8.58, "BCLP", "no"),
    "30F": ("F", 7.42, "CP", "no"),
    "31F": ("F", 5.42, "CP", "no"),
    "32M": ("M", 5.5, "UCLP", "no"),
    "33M": ("M", 6.42, "UCLP", "yes"),
    "34M": ("M", 5.25, "CP", "yes"),
    "35M": ("M", 3.42, "UCLP", "no"),
    "36M": ("M", 5.58, "BCLP", "no"),
    "37M": ("M", 7.58, "BCLP", "no"),
    "39M": ("M", 7.0, "CP", "yes"),
}


def wav_duration_seconds(wav_path):
    try:
        with contextlib.closing(wave.open(str(wav_path), "rb")) as wav_file:
            return wav_file.getnframes() / wav_file.getframerate()
    except (wave.Error, OSError, EOFError):
        return None


def read_prompt_text(txt_path):
    with open(txt_path, "r", encoding="utf-8", errors="replace") as prompt_file:
        first_line = prompt_file.readline().strip()
    return first_line


def build_inventory(config):
    raw_cleft_root = PROJECT_ROOT / config["paths"]["raw_cleft"]
    primary_types = set(config["split"]["primary_prompt_types"])
    rows = []
    problems = []
    speaker_dirs = sorted(raw_cleft_root.iterdir())
    for speaker_dir in speaker_dirs:
        if not speaker_dir.is_dir():
            continue
        speaker_id = speaker_dir.name
        stats = defaultdict(lambda: {"n": 0, "dur": 0.0, "words": 0})
        session_dirs = sorted(p for p in speaker_dir.iterdir() if p.is_dir())
        for session_dir in session_dirs:
            txt_files = sorted(session_dir.glob("*.txt"))
            for txt_path in txt_files:
                file_id = txt_path.stem
                prompt_type = file_id[-1]
                wav_path = txt_path.with_suffix(".wav")
                prompt = read_prompt_text(txt_path)
                duration = wav_duration_seconds(wav_path) if wav_path.exists() else None
                if not wav_path.exists():
                    problems.append(
                        f"{speaker_id}/{session_dir.name}/{file_id}: missing wav"
                    )
                elif duration is None:
                    problems.append(
                        f"{speaker_id}/{session_dir.name}/{file_id}: unreadable wav"
                    )
                entry = stats[prompt_type]
                entry["n"] += 1
                entry["dur"] += duration or 0.0
                entry["words"] += len(prompt.split())
        gender, age, cleft_type, other_medical = SPEAKER_METADATA[speaker_id]
        primary_count = 0
        primary_words = 0
        primary_duration = 0.0
        for prompt_type in primary_types:
            primary_count += stats[prompt_type]["n"]
            primary_words += stats[prompt_type]["words"]
            primary_duration += stats[prompt_type]["dur"]
        session_names = []
        for session_dir in session_dirs:
            session_names.append(session_dir.name)
        rows.append(
            {
                "speaker": speaker_id,
                "gender": gender,
                "age": age,
                "cleft_type": cleft_type,
                "other_medical": other_medical,
                "sessions": ";".join(session_names),
                "n_A": stats["A"]["n"],
                "n_B": stats["B"]["n"],
                "n_C": stats["C"]["n"],
                "n_E": stats["E"]["n"],
                "primary_utts": primary_count,
                "primary_words": primary_words,
                "primary_dur_min": round(primary_duration / 60, 2),
                "nonword_utts": stats["B"]["n"],
                "nonword_words": stats["B"]["words"],
            }
        )
    return rows, problems


def write_inventory_csv(rows, output_path):
    with open(output_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_split_manifest(config):
    manifest_path = (
        PROJECT_ROOT / config["paths"]["reports_data_audit"] / "split_manifest.json"
    )
    with open(manifest_path, "r", encoding="utf-8") as manifest_file:
        return json.load(manifest_file)


def load_flagged_ids(config):
    flags_path = (
        PROJECT_ROOT / config["paths"]["reports_data_audit"] / "quality_flags.json"
    )
    with open(flags_path, "r", encoding="utf-8") as flags_file:
        flags = json.load(flags_file)
    flagged_ids = set()
    for entry in flags["flagged_ids"]:
        flagged_ids.add(entry["id"])
    return flagged_ids


def load_b0_manifest(config):
    manifest_path = (
        PROJECT_ROOT / config["paths"]["reports_data_audit"] / "b0_manifest.json"
    )
    with open(manifest_path, "r", encoding="utf-8") as manifest_file:
        return json.load(manifest_file)


def collect_eval_items(config, mode):
    if mode == "b0":
        items = []
        for entry in load_b0_manifest(config):
            items.append(
                {
                    "id": entry["id"],
                    "speaker": entry["speaker"],
                    "ref": entry["prompt"],
                    "wav": entry["wav"],
                }
            )
        return items
    manifest = load_split_manifest(config)
    flagged_ids = load_flagged_ids(config)
    if mode.endswith("nonword"):
        role = "nonword"
    else:
        role = "primary"
    items = []
    for utterance in manifest["splits"]["test"]:
        if utterance["role"] != role:
            continue
        wav_path = Path("data/processed/cleft/test") / f"{utterance['id']}.wav"
        items.append(
            {
                "id": utterance["id"],
                "speaker": utterance["speaker"],
                "ref": utterance["prompt"],
                "wav": str(wav_path).replace("\\", "/"),
                "snr_flagged": utterance["id"] in flagged_ids,
            }
        )
    return items


def collect_training_items(config, split):
    from .normalization import norm_text

    manifest = load_split_manifest(config)
    flagged_ids = load_flagged_ids(config)
    items = []
    for utterance in manifest["splits"][split]:
        if utterance["role"] != "primary":
            continue
        if utterance["id"] in flagged_ids:
            continue
        items.append(
            {
                "id": utterance["id"],
                "speaker": utterance["speaker"],
                "ref": utterance["prompt"],
                "ref_norm": norm_text(utterance["prompt"]),
                "wav": f"data/processed/cleft/{split}/{utterance['id']}.wav",
            }
        )
    return items


def collect_speaker_utterances(config, speaker_id, sessions):
    raw_cleft_root = PROJECT_ROOT / config["paths"]["raw_cleft"]
    primary_types = set(config["split"]["primary_prompt_types"])
    nonword_types = set(config["split"]["nonword_prompt_types"])
    utterances = []
    for session in sessions:
        session_dir = raw_cleft_root / speaker_id / session
        if not session_dir.is_dir():
            continue
        txt_files = sorted(session_dir.glob("*.txt"))
        for txt_path in txt_files:
            wav_path = txt_path.with_suffix(".wav")
            if not wav_path.exists():
                continue
            prompt_type = txt_path.stem[-1]
            prompt = read_prompt_text(txt_path)
            if prompt_type in primary_types:
                role = "primary"
            elif prompt_type in nonword_types:
                role = "nonword"
            else:
                role = "exclude_swallow"
            utterances.append(
                {
                    "id": f"{speaker_id}-{session}-{txt_path.stem}",
                    "speaker": speaker_id,
                    "session": session,
                    "file": txt_path.stem,
                    "prompt_type": prompt_type,
                    "prompt": prompt,
                    "n_words": len(prompt.split()),
                    "wav": str(wav_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "role": role,
                }
            )
    return utterances


def build_split_manifest(config):
    import hashlib

    test_speakers = list(config["split"]["test_speakers"])
    val_speakers = list(config["split"]["val_speakers"])
    all_speakers = sorted(SPEAKER_METADATA.keys())
    train_speakers = []
    for speaker_id in all_speakers:
        if speaker_id in test_speakers or speaker_id in val_speakers:
            continue
        train_speakers.append(speaker_id)

    manifest = {
        "version": "1.0",
        "dataset": "UltraSuite core-cleft",
        "splits": {},
        "speakers": {
            "test": test_speakers,
            "val": val_speakers,
            "train": train_speakers,
        },
    }
    split_speakers = [
        ("train", train_speakers),
        ("val", val_speakers),
        ("test", test_speakers),
    ]
    for split, speakers in split_speakers:
        if split == "train":
            sessions = ["Assessment", "Therapy"]
        else:
            sessions = ["Assessment"]
        utterances = []
        for speaker_id in speakers:
            utterances.extend(collect_speaker_utterances(config, speaker_id, sessions))
        manifest["splits"][split] = utterances

    payload = json.dumps(manifest, sort_keys=True)
    manifest["sha256"] = hashlib.sha256(payload.encode()).hexdigest()
    return manifest


def estimate_snr_db(wav_path, frame_samples, native_sample_rate):
    import numpy as np

    with wave.open(str(wav_path), "rb") as wav_file:
        frame_count = wav_file.getnframes()
        samples = (
            np.frombuffer(wav_file.readframes(frame_count), dtype=np.int16).astype(
                np.float32
            )
            / 32768.0
        )
    if len(samples) < frame_samples * 4:
        return None, 0.0
    usable = len(samples) // frame_samples * frame_samples
    frames = samples[:usable].reshape(-1, frame_samples)
    rms_values = np.sqrt((frames**2).mean(axis=1)) + 1e-10
    db_values = 20 * np.log10(rms_values)
    noise_floor = np.percentile(db_values, 10)
    speech_level = np.percentile(db_values, 90)
    duration = float(len(samples) / native_sample_rate)
    return speech_level - noise_floor, duration


def run_snr_audit(config):
    manifest = load_split_manifest(config)
    preprocessing = config["preprocessing"]
    frame_samples = preprocessing["frame_samples"]
    native_sample_rate = preprocessing["native_sample_rate"]
    rows = []
    for split in ["train", "val", "test"]:
        for utterance in manifest["splits"][split]:
            if utterance["role"] == "exclude_swallow":
                continue
            snr_db, duration = estimate_snr_db(
                PROJECT_ROOT / utterance["wav"], frame_samples, native_sample_rate
            )
            rows.append(
                {
                    "split": split,
                    "id": utterance["id"],
                    "speaker": utterance["speaker"],
                    "role": utterance["role"],
                    "snr_db": float(round(snr_db, 1)) if snr_db else None,
                    "dur": round(duration, 2),
                }
            )
    return rows


def build_quality_flags(config, snr_rows):
    threshold = config["preprocessing"]["snr_threshold"]
    flagged = []
    for row in snr_rows:
        if row["snr_db"] is not None and row["snr_db"] < threshold:
            flagged.append(
                {
                    "id": row["id"],
                    "split": row["split"],
                    "snr_db": row["snr_db"],
                    "role": row["role"],
                }
            )
    flagged.sort(key=lambda entry: entry["snr_db"])
    flags = {
        "version": "1.0",
        "rule": f"exclude from primary metrics if estimated SNR < {threshold:g} dB (frame-RMS p90-p10, 23ms frames); sensitivity analysis reports all-utts WER; identical rule for B0/E1/E2",
        "threshold_db": threshold,
        "flagged_count": len(flagged),
        "flagged_ids": flagged,
        "speaker_notes": {
            "03F": "consistently noisy (median 13.7 dB); kept in test for UCLP/age coverage; 5 worst utts are nonwords",
            "05M": "noisy (median 9.4 dB); train-only, natural noise augmentation",
            "36M": "median 18.1 dB p10 14.4 — borderline, watch per-speaker WER breakdown",
        },
    }
    return flags
