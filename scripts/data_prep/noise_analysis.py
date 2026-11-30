"""Noise/SNR audit: per-utterance SNR estimate (90th pct frame RMS vs 10th pct), per-speaker aggregates."""
import json
import wave
import numpy as np
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = json.loads((ROOT / "reports" / "split_manifest.json").read_text(encoding="utf-8"))
OUT = ROOT / "reports"

FRAME = 512  # ~23ms at 22.05kHz


def snr_estimate(path):
    with wave.open(str(path), "rb") as w:
        n = w.getnframes()
        x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    if len(x) < FRAME * 4:
        return None, 0.0
    frames = x[: len(x) // FRAME * FRAME].reshape(-1, FRAME)
    rms = np.sqrt((frames ** 2).mean(axis=1)) + 1e-10
    db = 20 * np.log10(rms)
    noise = np.percentile(db, 10)
    speech = np.percentile(db, 90)
    return speech - noise, float(len(x) / 22050)


def main():
    rows = []
    for split in ["train", "val", "test"]:
        for u in MANIFEST["splits"][split]:
            if u["role"] == "exclude_swallow":
                continue
            snr, dur = snr_estimate(ROOT / u["wav"])
            rows.append({"split": split, "id": u["id"], "speaker": u["speaker"],
                         "role": u["role"], "snr_db": float(round(snr, 1)) if snr else None,
                         "dur": round(dur, 2)})

    with open(OUT / "snr_audit.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)

    snrs = np.array([r["snr_db"] for r in rows if r["snr_db"] is not None])
    print(f"utts analyzed: {len(rows)}  SNR dB: p5={np.percentile(snrs,5):.1f} "
          f"p25={np.percentile(snrs,25):.1f} median={np.median(snrs):.1f} "
          f"p75={np.percentile(snrs,75):.1f} p95={np.percentile(snrs,95):.1f}")

    print(f"\n{'spk':>4} {'split':>5} {'n':>4} {'median':>7} {'p10':>6} {'min':>6}")
    per_spk = defaultdict(list)
    for r in rows:
        if r["snr_db"] is not None:
            per_spk[(r["speaker"], r["split"])].append(r["snr_db"])
    for (spk, split), v in sorted(per_spk.items()):
        a = np.array(v)
        flag = " <<<" if np.median(a) < 12 or a.min() < 5 else ""
        print(f"{spk:>4} {split:>5} {len(a):>4} {np.median(a):>7.1f} "
              f"{np.percentile(a,10):>6.1f} {a.min():>6.1f}{flag}")

    bad = [r for r in rows if r["snr_db"] is not None and r["snr_db"] < 8]
    print(f"\nutts with SNR < 8 dB: {len(bad)}")
    for r in sorted(bad, key=lambda r: r["snr_db"])[:25]:
        print(f"  {r['snr_db']:>5} dB  {r['split']:>5}  {r['id']}")

    # eval-split risk: bad utts in test/val
    bad_eval = [r for r in bad if r["split"] in ("test", "val")]
    print(f"\nbad utts inside test/val: {len(bad_eval)}")
    for r in bad_eval:
        print(f"  {r['snr_db']:>5} dB  {r['split']:>5}  {r['id']}")


if __name__ == "__main__":
    main()
