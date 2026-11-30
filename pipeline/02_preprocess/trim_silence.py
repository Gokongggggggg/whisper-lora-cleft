"""Trim leading/trailing silence from all eval/train wavs. Identical processing for every condition (B0/E1/E2)."""
import json
import wave
import numpy as np
import soundfile as sf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
TOP_DB = 40       # silence = >40 dB below peak
PAD_MS = 100      # keep 100 ms padding


def trim(src: Path, dst: Path):
    x, sr = sf.read(str(src), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    frame = int(0.025 * sr)
    n = len(x) // frame
    rms = np.sqrt((x[: n * frame].reshape(n, frame) ** 2).mean(axis=1)) + 1e-10
    db = 20 * np.log10(rms)
    thresh = db.max() - TOP_DB
    active = np.where(db >= thresh)[0]
    if len(active) == 0:
        y = x
    else:
        pad = int(PAD_MS / 1000 * sr)
        s = max(0, active[0] * frame - pad)
        e = min(len(x), (active[-1] + 1) * frame + pad)
        y = x[s:e]
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), y, sr)
    return len(x) / sr, len(y) / sr


def main():
    manifest = json.loads((ROOT / "reports" / "split_manifest.json").read_text(encoding="utf-8"))
    log = []
    for split in ["train", "val", "test"]:
        for u in manifest["splits"][split]:
            if u["role"] == "exclude_swallow":
                continue
            src = ROOT / u["wav"]
            dst = PROCESSED / "cleft" / split / f"{u['id']}.wav"
            d0, d1 = trim(src, dst)
            log.append({"id": u["id"], "split": split, "orig_sec": round(d0, 2),
                        "trimmed_sec": round(d1, 2), "out": str(dst.relative_to(ROOT)).replace("\\", "/")})
    # LibriSpeech handled separately in build_b0.py
    with open(ROOT / "reports" / "preprocess_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1)
    tot0 = sum(r["orig_sec"] for r in log)
    tot1 = sum(r["trimmed_sec"] for r in log)
    print(f"trimmed {len(log)} wavs: {tot0/60:.1f} min -> {tot1/60:.1f} min ({100*(1-tot1/tot0):.0f}% silence removed)")


if __name__ == "__main__":
    main()
