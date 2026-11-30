"""M1 inventory: per-speaker utterance/duration/word stats for UPX cleft dataset."""
import csv
import wave
import contextlib
from pathlib import Path
from collections import defaultdict

DATA = Path(__file__).resolve().parents[2] / "data" / "core-cleft" / "core"
OUT = Path(__file__).resolve().parents[2] / "reports"

# speaker_id: (gender, age_years, cleft_type, other_medical) — from ultrasuite.github.io/data/cleft/
META = {
    "01M": ("M", 10.42, "BCLP", "no"), "03F": ("F", 5.83, "UCLP", "no"),
    "05M": ("M", 10.75, "UCLP", "no"), "06M": ("M", 9.75, "UCLP", "no"),
    "07M": ("M", 9.75, "UCLP", "no"), "09M": ("M", 9.33, "UCLP", "yes"),
    "11M": ("M", 4.42, "CP", "no"), "12F": ("F", 5.42, "CP", "yes"),
    "14F": ("F", 5.33, "BCLP", "no"), "15F": ("F", 4.75, "UCLP", "yes"),
    "16M": ("M", 9.33, "UCLP", "no"), "17F": ("F", 4.42, "BCLP", "no"),
    "18F": ("F", 5.25, "UCLP", "no"), "19F": ("F", 3.58, "CP", "yes"),
    "20F": ("F", 7.75, "CP", "no"), "21M": ("M", 9.5, "CP", "no"),
    "24M": ("M", 6.33, "CP", "yes"), "25M": ("M", 4.33, "CP", "no"),
    "26M": ("M", 4.67, "BCLP", "no"), "28F": ("F", 8.58, "BCLP", "no"),
    "30F": ("F", 7.42, "CP", "no"), "31F": ("F", 5.42, "CP", "no"),
    "32M": ("M", 5.5, "UCLP", "no"), "33M": ("M", 6.42, "UCLP", "yes"),
    "34M": ("M", 5.25, "CP", "yes"), "35M": ("M", 3.42, "UCLP", "no"),
    "36M": ("M", 5.58, "BCLP", "no"), "37M": ("M", 7.58, "BCLP", "no"),
    "39M": ("M", 7.0, "CP", "yes"),
}

# A = wordlists (real words), B = nonwords, C = sentences (real words), E = swallow task (exclude)
PRIMARY = {"A", "C"}


def wav_duration(path):
    try:
        with contextlib.closing(wave.open(str(path), "rb")) as w:
            return w.getnframes() / w.getframerate()
    except Exception:
        return None


def main():
    rows = []
    problems = []
    for spk_dir in sorted(DATA.iterdir()):
        if not spk_dir.is_dir():
            continue
        spk = spk_dir.name
        stats = defaultdict(lambda: {"n": 0, "dur": 0.0, "words": 0})
        for session_dir in sorted(p for p in spk_dir.iterdir() if p.is_dir()):
            for txt in sorted(session_dir.glob("*.txt")):
                fid = txt.stem
                ptype = fid[-1]
                wav = txt.with_suffix(".wav")
                prompt = txt.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
                dur = wav_duration(wav) if wav.exists() else None
                if not wav.exists():
                    problems.append(f"{spk}/{session_dir.name}/{fid}: missing wav")
                elif dur is None:
                    problems.append(f"{spk}/{session_dir.name}/{fid}: unreadable wav")
                s = stats[ptype]
                s["n"] += 1
                s["dur"] += dur or 0.0
                s["words"] += len(prompt.split())
        gender, age, cleft, other = META[spk]
        prim_n = sum(stats[t]["n"] for t in PRIMARY)
        prim_words = sum(stats[t]["words"] for t in PRIMARY)
        prim_dur = sum(stats[t]["dur"] for t in PRIMARY)
        rows.append({
            "speaker": spk, "gender": gender, "age": age, "cleft_type": cleft,
            "other_medical": other,
            "sessions": ";".join(p.name for p in spk_dir.iterdir() if p.is_dir()),
            "n_A": stats["A"]["n"], "n_B": stats["B"]["n"],
            "n_C": stats["C"]["n"], "n_E": stats["E"]["n"],
            "primary_utts": prim_n, "primary_words": prim_words,
            "primary_dur_min": round(prim_dur / 60, 2),
            "nonword_utts": stats["B"]["n"], "nonword_words": stats["B"]["words"],
        })

    OUT.mkdir(exist_ok=True)
    with open(OUT / "inventory.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    tot = lambda k: sum(r[k] for r in rows)
    print(f"speakers: {len(rows)}")
    print(f"primary (A+C) utts: {tot('primary_utts')}  words: {tot('primary_words')}  dur_min: {tot('primary_dur_min'):.1f}")
    print(f"nonword (B) utts: {tot('nonword_utts')}  words: {tot('nonword_words')}")
    print(f"swallow (E) utts: {tot('n_E')}")
    print(f"\n{'spk':>4} {'age':>5} {'cleft':>5} {'A':>4} {'C':>4} {'prim':>5} {'words':>6} {'min':>6} {'B':>4}  sessions")
    for r in rows:
        print(f"{r['speaker']:>4} {r['age']:>5} {r['cleft_type']:>5} {r['n_A']:>4} {r['n_C']:>4} "
              f"{r['primary_utts']:>5} {r['primary_words']:>6} {r['primary_dur_min']:>6} {r['n_B']:>4}  {r['sessions']}")
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print(" ", p)
    else:
        print("\nno missing/unreadable wavs")


if __name__ == "__main__":
    main()
