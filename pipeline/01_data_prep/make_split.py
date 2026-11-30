"""M1 split: stratified by cleft-type + age, frozen manifest. Run once; do not re-run after eval starts."""
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports"

# Selection rules (decided from inventory.csv BEFORE any eval):
# - test/val speakers must have >= 15 primary (A+C) utterances and >= 100 primary words
# - test covers all 3 cleft types + wide age range (4-11y)
# - eval speakers use Assessment session only; Therapy audio goes to train speakers only
# - sparse speakers (19F, 26M, 32M, 34M, 05M) are train-only
TEST = ["01M", "03F", "11M", "16M", "30F"]
VAL = ["09M", "12F", "14F"]
# everyone else trains (21 speakers, incl. sparse ones and Therapy sessions)
ALL = ["01M", "03F", "05M", "06M", "07M", "09M", "11M", "12F", "14F", "15F",
       "16M", "17F", "18F", "19F", "20F", "21M", "24M", "25M", "26M", "28F",
       "30F", "31F", "32M", "33M", "34M", "35M", "36M", "37M", "39M"]
TRAIN = [s for s in ALL if s not in TEST and s not in VAL]

CORE = ROOT / "data" / "core-cleft" / "core"
PRIMARY = {"A", "C"}


def utterances(spk, sessions):
    out = []
    for sess in sessions:
        d = CORE / spk / sess
        if not d.is_dir():
            continue
        for txt in sorted(d.glob("*.txt")):
            ptype = txt.stem[-1]
            wav = txt.with_suffix(".wav")
            if not wav.exists():
                continue
            prompt = txt.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
            out.append({
                "id": f"{spk}-{sess}-{txt.stem}",
                "speaker": spk, "session": sess, "file": txt.stem,
                "prompt_type": ptype,
                "prompt": prompt,
                "n_words": len(prompt.split()),
                "wav": str(wav.relative_to(ROOT)).replace("\\", "/"),
                "role": "primary" if ptype in PRIMARY else
                        ("nonword" if ptype == "B" else "exclude_swallow"),
            })
    return out


def main():
    manifest = {"version": "1.0", "dataset": "UltraSuite core-cleft",
                "splits": {}, "speakers": {"test": TEST, "val": VAL, "train": TRAIN}}
    for split, speakers in [("train", TRAIN), ("val", VAL), ("test", TEST)]:
        sessions = ["Assessment", "Therapy"] if split == "train" else ["Assessment"]
        utts = [u for s in speakers for u in utterances(s, sessions)]
        manifest["splits"][split] = utts

    payload = json.dumps(manifest, sort_keys=True)
    manifest["sha256"] = hashlib.sha256(payload.encode()).hexdigest()

    OUT.mkdir(exist_ok=True)
    with open(OUT / "split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)

    for split in ["train", "val", "test"]:
        utts = manifest["splits"][split]
        prim = [u for u in utts if u["role"] == "primary"]
        nw = [u for u in utts if u["role"] == "nonword"]
        print(f"{split:>5}: speakers={len(manifest['speakers'][split]):>2} "
              f"total_utts={len(utts):>4} primary={len(prim):>4} "
              f"primary_words={sum(u['n_words'] for u in prim):>5} "
              f"nonword_utts={len(nw):>4}")

    # test cleft-type / age coverage
    meta = {"01M": ("BCLP", 10.42), "03F": ("UCLP", 5.83), "11M": ("CP", 4.42),
            "16M": ("UCLP", 9.33), "30F": ("CP", 7.42)}
    print("\ntest coverage:", {s: meta[s] for s in TEST})
    print("manifest sha256:", manifest["sha256"][:16], "...")


if __name__ == "__main__":
    main()
