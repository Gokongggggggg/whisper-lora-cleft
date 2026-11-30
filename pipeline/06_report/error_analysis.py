"""M4 error analysis: compare E1 (pretrained) vs E2 (LoRA) per-utterance on frozen test split.
Usage: python pipeline/06_report/error_analysis.py [--e1 reports/eval_e1_small.en.json] [--e2 reports/eval_e1_lora.json]
Outputs: reports/M4_error_analysis.md + reports/error_analysis.json
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import jiwer

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"


def utt_wer(ref, hyp):
    p = jiwer.process_words(ref, hyp)
    return p.wer * 100, p.substitutions, p.deletions, p.insertions


def _iter_chunks(alignments):
    for a in alignments:
        if isinstance(a, list):
            yield from _iter_chunks(a)
        else:
            yield a


def confusion_pairs(evals):
    """Extract substitution pairs (ref_word -> hyp_word) via jiwer alignment."""
    pairs = Counter()
    for r in evals:
        ref_words = r["ref_n"].split()
        hyp_words = r["hyp_n"].split()
        out = jiwer.process_words(r["ref_n"], r["hyp_n"])
        for chunk in _iter_chunks(out.alignments):
            if chunk.type == "substitute":
                for rw, hw in zip(ref_words[chunk.ref_start_idx:chunk.ref_end_idx],
                                  hyp_words[chunk.hyp_start_idx:chunk.hyp_end_idx]):
                    pairs[(rw, hw)] += 1
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", default="reports/eval_e1_small.en.json")
    ap.add_argument("--e2", default="reports/eval_e1_lora.json")
    ap.add_argument("--nw1", default="reports/eval_e1-nonword_small.en.json")
    ap.add_argument("--nw2", default="reports/eval_e1-nonword_lora.json")
    args = ap.parse_args()

    e1 = json.loads((ROOT / args.e1).read_text(encoding="utf-8"))
    e2 = json.loads((ROOT / args.e2).read_text(encoding="utf-8"))
    e1u = {u["id"]: u for u in e1["utterances"]}
    e2u = {u["id"]: u for u in e2["utterances"]}
    common = sorted(set(e1u) & set(e2u))

    rows, improved, regressed = [], [], []
    for uid in common:
        a, b = e1u[uid], e2u[uid]
        w1, s1, d1, i1 = utt_wer(a["ref_n"], a["hyp_n"])
        w2, s2, d2, i2 = utt_wer(b["ref_n"], b["hyp_n"])
        row = {"id": uid, "speaker": a["speaker"], "ref": a["ref_n"],
               "hyp_e1": a["hyp_n"], "hyp_e2": b["hyp_n"],
               "wer_e1": round(w1, 1), "wer_e2": round(w2, 1),
               "delta": round(w2 - w1, 1)}
        rows.append(row)
        (improved if row["delta"] < -1 else regressed if row["delta"] > 1 else []).append(row)

    improved.sort(key=lambda r: r["delta"])
    regressed.sort(key=lambda r: -r["delta"])

    sub_e1 = confusion_pairs([e1u[u] for u in common])
    sub_e2 = confusion_pairs([e2u[u] for u in common])

    per_spk = defaultdict(lambda: {"e1": [], "e2": []})
    for r in rows:
        per_spk[r["speaker"]]["e1"].append(r["wer_e1"])
        per_spk[r["speaker"]]["e2"].append(r["wer_e2"])

    summary = {
        "n_utts": len(rows),
        "mean_wer_e1": round(sum(r["wer_e1"] for r in rows) / len(rows), 2),
        "mean_wer_e2": round(sum(r["wer_e2"] for r in rows) / len(rows), 2),
        "improved_utts": len(improved), "regressed_utts": len(regressed),
        "unchanged_utts": len(rows) - len(improved) - len(regressed),
        "per_speaker": {s: {"e1": round(sum(v["e1"]) / len(v["e1"]), 1),
                            "e2": round(sum(v["e2"]) / len(v["e2"]), 1)} for s, v in sorted(per_spk.items())},
        "top_substitutions_e1": [f"{a}->{b} (x{n})" for (a, b), n in sub_e1.most_common(15)],
        "top_substitutions_e2": [f"{a}->{b} (x{n})" for (a, b), n in sub_e2.most_common(15)],
    }

    # nonword comparison if both exist
    nw = None
    nw1p, nw2p = ROOT / args.nw1, ROOT / args.nw2
    if nw1p.exists() and nw2p.exists():
        n1 = json.loads(nw1p.read_text(encoding="utf-8"))
        n2 = json.loads(nw2p.read_text(encoding="utf-8"))
        nw = {"wer_e1": n1["wer_primary"]["wer"], "wer_e2": n2["wer_primary"]["wer"],
              "cer_e1": n1["cer_primary"]["cer"], "cer_e2": n2["cer_primary"]["cer"],
              "I_e1": n1["wer_primary"]["I"], "I_e2": n2["wer_primary"]["I"]}
        summary["nonword"] = nw

    (REPORTS / "error_analysis.json").write_text(json.dumps({"summary": summary, "utterances": rows}, indent=1), encoding="utf-8")

    # markdown report
    md = ["# M4 Error Analysis — E1 (pretrained) vs E2 (LoRA) on frozen test split\n"]
    md.append(f"- Utterances compared: {summary['n_utts']}")
    md.append(f"- Mean utt-level WER: E1 {summary['mean_wer_e1']}% -> E2 {summary['mean_wer_e2']}%")
    md.append(f"- Improved: {summary['improved_utts']} | Regressed: {summary['regressed_utts']} | Unchanged: {summary['unchanged_utts']}")
    md.append("\n## Per-speaker mean WER\n| speaker | E1 | E2 | delta |")
    md.append("|---|---|---|---|")
    for s, v in summary["per_speaker"].items():
        md.append(f"| {s} | {v['e1']}% | {v['e2']}% | {round(v['e2']-v['e1'],1):+} |")
    if nw:
        md.append(f"\n## Nonword (secondary)\n- WER: {nw['wer_e1']}% -> {nw['wer_e2']}% | CER: {nw['cer_e1']}% -> {nw['cer_e2']}% | Insertions: {nw['I_e1']} -> {nw['I_e2']}")
    md.append("\n## Top substitution patterns E1\n" + "\n".join(f"- {x}" for x in summary["top_substitutions_e1"]))
    md.append("\n## Top substitution patterns E2\n" + "\n".join(f"- {x}" for x in summary["top_substitutions_e2"]))
    md.append("\n## Biggest improvements (10)")
    for r in improved[:10]:
        md.append(f"- **{r['id']}** ({r['wer_e1']}% -> {r['wer_e2']}%)\n  - ref: `{r['ref']}`\n  - E1: `{r['hyp_e1']}`\n  - E2: `{r['hyp_e2']}`")
    md.append("\n## Biggest regressions (10)")
    for r in regressed[:10]:
        md.append(f"- **{r['id']}** ({r['wer_e1']}% -> {r['wer_e2']}%)\n  - ref: `{r['ref']}`\n  - E1: `{r['hyp_e1']}`\n  - E2: `{r['hyp_e2']}`")
    (REPORTS / "M4_error_analysis.md").write_text("\n".join(md), encoding="utf-8")

    print(json.dumps({k: v for k, v in summary.items() if k != "utterances"}, indent=1)[:2000])
    print(f"\nsaved -> reports/M4_error_analysis.md, reports/error_analysis.json")


if __name__ == "__main__":
    main()
