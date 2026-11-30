"""Build B0 clean-English eval set from LibriSpeech test-clean, word-budget matched to cleft test set (~1061 words)."""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trim_silence import trim, PROCESSED

ROOT = Path(__file__).resolve().parents[2]
LIBRI = ROOT / "data" / "librispeech" / "LibriSpeech" / "test-clean"
WORD_BUDGET = 1061  # match cleft test primary words


def main():
    random.seed(42)
    items = []
    for spk_dir in sorted(LIBRI.iterdir()):
        if not spk_dir.is_dir():
            continue
        for chap in sorted(spk_dir.iterdir()):
            for trans in sorted(chap.glob("*.trans.txt")):
                for line in trans.read_text(encoding="utf-8").splitlines():
                    uid, text = line.split(" ", 1)
                    flac = chap / f"{uid}.flac"
                    if flac.exists():
                        items.append((spk_dir.name, uid, text.strip(), str(flac)))
    # take utterances round-robin across speakers until budget met
    chosen, words = [], 0
    random.shuffle(items)
    for spk, uid, text, flac in items:
        if words >= WORD_BUDGET:
            break
        chosen.append({"id": uid, "speaker": spk, "prompt": text,
                       "n_words": len(text.split()), "src_wav": flac})
        words += len(text.split())

    manifest = []
    for it in chosen:
        dst = PROCESSED / "librispeech" / f"{it['id']}.wav"
        d0, d1 = trim(Path(it["src_wav"]), dst)
        manifest.append({"id": it["id"], "speaker": it["speaker"], "prompt": it["prompt"],
                         "n_words": it["n_words"], "orig_sec": round(d0, 2), "trimmed_sec": round(d1, 2),
                         "wav": str(dst.relative_to(ROOT)).replace("\\", "/")})

    with open(ROOT / "reports" / "b0_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print(f"B0 set: {len(manifest)} utts, {sum(m['n_words'] for m in manifest)} words, "
          f"{sum(m['trimmed_sec'] for m in manifest)/60:.1f} min, {len(set(m['speaker'] for m in manifest))} speakers")


if __name__ == "__main__":
    main()
