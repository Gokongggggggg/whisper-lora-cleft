"""Error analysis (E1 vs E2) and final Markdown report generation."""

import json
from collections import Counter, defaultdict

import jiwer

from .config import PROJECT_ROOT


def load_json(relative_path):
    path = PROJECT_ROOT / relative_path
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def utterance_wer(reference, hypothesis):
    processed = jiwer.process_words(reference, hypothesis)
    return processed.wer * 100


def iter_alignment_chunks(alignments):
    for alignment in alignments:
        if isinstance(alignment, list):
            yield from iter_alignment_chunks(alignment)
        else:
            yield alignment


def confusion_pairs(utterances):
    pairs = Counter()
    for utterance in utterances:
        reference_words = utterance["ref_n"].split()
        hypothesis_words = utterance["hyp_n"].split()
        processed = jiwer.process_words(utterance["ref_n"], utterance["hyp_n"])
        for chunk in iter_alignment_chunks(processed.alignments):
            if chunk.type == "substitute":
                ref_slice = reference_words[chunk.ref_start_idx : chunk.ref_end_idx]
                hyp_slice = hypothesis_words[chunk.hyp_start_idx : chunk.hyp_end_idx]
                for ref_word, hyp_word in zip(ref_slice, hyp_slice):
                    pairs[(ref_word, hyp_word)] += 1
    return pairs


def run_error_analysis(
    config, e1_path=None, e2_path=None, nw1_path=None, nw2_path=None
):
    metrics_dir = config["paths"]["reports_metrics"]
    summary_dir = config["paths"]["reports_summary"]
    e1_path = e1_path or f"{metrics_dir}/eval_e1_small.en.json"
    e2_path = e2_path or f"{metrics_dir}/eval_e1_lora.json"
    nw1_path = nw1_path or f"{metrics_dir}/eval_e1-nonword_small.en.json"
    nw2_path = nw2_path or f"{metrics_dir}/eval_e1-nonword_lora.json"

    e1 = load_json(e1_path)
    e2 = load_json(e2_path)
    if e1 is None or e2 is None:
        raise FileNotFoundError(f"missing eval JSON: {e1_path} or {e2_path}")

    e1_by_id = {}
    for utterance in e1["utterances"]:
        e1_by_id[utterance["id"]] = utterance
    e2_by_id = {}
    for utterance in e2["utterances"]:
        e2_by_id[utterance["id"]] = utterance
    common_ids = sorted(set(e1_by_id) & set(e2_by_id))

    rows = []
    improved = []
    regressed = []
    for utterance_id in common_ids:
        first = e1_by_id[utterance_id]
        second = e2_by_id[utterance_id]
        wer_e1 = utterance_wer(first["ref_n"], first["hyp_n"])
        wer_e2 = utterance_wer(second["ref_n"], second["hyp_n"])
        row = {
            "id": utterance_id,
            "speaker": first["speaker"],
            "ref": first["ref_n"],
            "hyp_e1": first["hyp_n"],
            "hyp_e2": second["hyp_n"],
            "wer_e1": round(wer_e1, 1),
            "wer_e2": round(wer_e2, 1),
            "delta": round(wer_e2 - wer_e1, 1),
        }
        rows.append(row)
        if row["delta"] < -1:
            improved.append(row)
        elif row["delta"] > 1:
            regressed.append(row)
    improved.sort(key=lambda r: r["delta"])
    regressed.sort(key=lambda r: -r["delta"])

    sub_e1 = confusion_pairs([e1_by_id[u] for u in common_ids])
    sub_e2 = confusion_pairs([e2_by_id[u] for u in common_ids])

    per_speaker = defaultdict(lambda: {"e1": [], "e2": []})
    for row in rows:
        per_speaker[row["speaker"]]["e1"].append(row["wer_e1"])
        per_speaker[row["speaker"]]["e2"].append(row["wer_e2"])

    mean_e1 = sum(r["wer_e1"] for r in rows) / len(rows)
    mean_e2 = sum(r["wer_e2"] for r in rows) / len(rows)
    speaker_summary = {}
    for speaker in sorted(per_speaker.keys()):
        values = per_speaker[speaker]
        speaker_summary[speaker] = {
            "e1": round(sum(values["e1"]) / len(values["e1"]), 1),
            "e2": round(sum(values["e2"]) / len(values["e2"]), 1),
        }

    top_e1 = []
    for (ref_word, hyp_word), count in sub_e1.most_common(15):
        top_e1.append(f"{ref_word}->{hyp_word} (x{count})")
    top_e2 = []
    for (ref_word, hyp_word), count in sub_e2.most_common(15):
        top_e2.append(f"{ref_word}->{hyp_word} (x{count})")

    summary = {
        "n_utts": len(rows),
        "mean_wer_e1": round(mean_e1, 2),
        "mean_wer_e2": round(mean_e2, 2),
        "improved_utts": len(improved),
        "regressed_utts": len(regressed),
        "unchanged_utts": len(rows) - len(improved) - len(regressed),
        "per_speaker": speaker_summary,
        "top_substitutions_e1": top_e1,
        "top_substitutions_e2": top_e2,
    }

    nw1 = load_json(nw1_path)
    nw2 = load_json(nw2_path)
    if nw1 is not None and nw2 is not None:
        summary["nonword"] = {
            "wer_e1": nw1["wer_primary"]["wer"],
            "wer_e2": nw2["wer_primary"]["wer"],
            "cer_e1": nw1["cer_primary"]["cer"],
            "cer_e2": nw2["cer_primary"]["cer"],
            "I_e1": nw1["wer_primary"]["I"],
            "I_e2": nw2["wer_primary"]["I"],
        }

    with open(
        PROJECT_ROOT / metrics_dir / "error_analysis.json", "w", encoding="utf-8"
    ) as handle:
        json.dump({"summary": summary, "utterances": rows}, handle, indent=1)

    lines = [
        "# M4 Error Analysis — E1 (pretrained) vs E2 (LoRA) on frozen test split",
        "",
    ]
    lines.append(f"- Utterances compared: {summary['n_utts']}")
    lines.append(
        f"- Mean utt-level WER: E1 {summary['mean_wer_e1']}% -> E2 {summary['mean_wer_e2']}%"
    )
    lines.append(
        f"- Improved: {summary['improved_utts']} | Regressed: {summary['regressed_utts']} | Unchanged: {summary['unchanged_utts']}"
    )
    lines.append("")
    lines.append("## Per-speaker mean WER")
    lines.append("| speaker | E1 | E2 | delta |")
    lines.append("|---|---|---|---|")
    for speaker, values in speaker_summary.items():
        lines.append(
            f"| {speaker} | {values['e1']}% | {values['e2']}% | {round(values['e2'] - values['e1'], 1):+} |"
        )
    if "nonword" in summary:
        nw = summary["nonword"]
        lines.append("")
        lines.append("## Nonword (secondary)")
        lines.append(
            f"- WER: {nw['wer_e1']}% -> {nw['wer_e2']}% | CER: {nw['cer_e1']}% -> {nw['cer_e2']}% | Insertions: {nw['I_e1']} -> {nw['I_e2']}"
        )
    lines.append("")
    lines.append("## Top substitution patterns E1")
    for entry in top_e1:
        lines.append(f"- {entry}")
    lines.append("")
    lines.append("## Top substitution patterns E2")
    for entry in top_e2:
        lines.append(f"- {entry}")
    lines.append("")
    lines.append("## Biggest improvements (10)")
    for row in improved[:10]:
        lines.append(f"- **{row['id']}** ({row['wer_e1']}% -> {row['wer_e2']}%)")
        lines.append(f"  - ref: `{row['ref']}`")
        lines.append(f"  - E1: `{row['hyp_e1']}`")
        lines.append(f"  - E2: `{row['hyp_e2']}`")
    lines.append("")
    lines.append("## Biggest regressions (10)")
    for row in regressed[:10]:
        lines.append(f"- **{row['id']}** ({row['wer_e1']}% -> {row['wer_e2']}%)")
        lines.append(f"  - ref: `{row['ref']}`")
        lines.append(f"  - E1: `{row['hyp_e1']}`")
        lines.append(f"  - E2: `{row['hyp_e2']}`")
    with open(
        PROJECT_ROOT / summary_dir / "M4_error_analysis.md", "w", encoding="utf-8"
    ) as handle:
        handle.write("\n".join(lines))

    print(
        json.dumps({k: v for k, v in summary.items() if k != "utterances"}, indent=1)[
            :2000
        ]
    )
    print(
        f"saved -> {summary_dir}/M4_error_analysis.md, {metrics_dir}/error_analysis.json"
    )
    return summary


SPEAKER_PROFILE = {
    "01M": ("BCLP", 10.4),
    "03F": ("UCLP", 5.8),
    "11M": ("CP", 4.4),
    "16M": ("UCLP", 9.3),
    "30F": ("CP", 7.4),
}


def generate_final_report(config):
    metrics_dir = config["paths"]["reports_metrics"]
    summary_dir = config["paths"]["reports_summary"]
    b0 = load_json(f"{metrics_dir}/eval_b0_small.en.json")
    e1 = load_json(f"{metrics_dir}/eval_e1_small.en.json")
    e2 = load_json(f"{metrics_dir}/eval_e1_lora.json")
    nw1 = load_json(f"{metrics_dir}/eval_e1-nonword_small.en.json")
    nw2 = load_json(f"{metrics_dir}/eval_e1-nonword_lora.json")
    train_log = load_json("models/lora_cleft/train_log.json")
    error_analysis = load_json(f"{metrics_dir}/error_analysis.json")

    lines = []
    lines.append(
        "# Model Track Final Report — LoRA Adaptation of Whisper small.en for Cleft Speech"
    )
    lines.append("")
    lines.append(
        "Date: 2026-11-30 · Protocol v1.1 (frozen) · Dataset: UltraSuite core-cleft (CC BY-NC 4.0), split v1.0"
    )
    lines.append("")
    lines.append("## Experiment design")
    lines.append("| Cond | Model | Audio | Answers |")
    lines.append("|---|---|---|---|")
    lines.append(
        "| B0 | whisper small.en pretrained | LibriSpeech test-clean (49 utts/1079w/26 spk) | sistem sehat? |"
    )
    lines.append(
        "| E1 | whisper small.en pretrained | UPX cleft frozen test (154 utts/1061w/5 spk) | seberapa besar gap? |"
    )
    lines.append(
        "| E2 | + LoRA r16 (train 21 spk, 483 utts) | test set IDENTIK E1 | adaptasi nutup berapa gap? |"
    )
    lines.append("")
    lines.append(
        "Protocol: anti-hallucination decoding (no_repeat_ngram=3, rep_penalty=1.2, max_new_tokens=80), custom normalizer (per-digit expansion), SNR<8dB excluded from primary (sensitivity = all utts), jiwer WER/CER."
    )
    lines.append("")

    if b0 and e1:
        gap = round(e1["wer_primary"]["wer"] - b0["wer_primary"]["wer"], 2)
        lines.append("## Headline results")
        lines.append("")
        lines.append("| Cond | WER primary | CER | S | D | I | RTF |")
        lines.append("|---|---|---|---|---|---|---|")
        table_rows = [("B0 clean", b0), ("E1 cleft pretrained", e1)]
        if e2:
            table_rows.append(("E2 cleft LoRA", e2))
        for name, result in table_rows:
            block = result["wer_primary"]
            cer_value = (
                result["cer_primary"]["cer"] if result.get("cer_primary") else "-"
            )
            lines.append(
                f"| {name} | **{block['wer']}%** | {cer_value}% | {block['S']} | {block['D']} | {block['I']} | {result['rtf']} |"
            )
        lines.append("")
        ratio = round(e1["wer_primary"]["wer"] / b0["wer_primary"]["wer"], 1)
        lines.append(f"**Gap B0->E1 = {gap} poin absolut ({ratio}x).**")
        if e2:
            delta = round(e1["wer_primary"]["wer"] - e2["wer_primary"]["wer"], 2)
            closed = round(100 * delta / gap, 1) if gap else 0
            if delta > 0:
                lines.append(
                    f"**Delta E1->E2 = {delta:+} poin** — LoRA menutup **{closed}%** dari gap B0->E1."
                )
            else:
                lines.append(
                    f"**Delta E1->E2 = {delta:+} poin** — LoRA tidak menutup gap (negative/no-change result, tetap valid)."
                )
            lines.append(f"E2 sensitivity (all utts): {e2['wer_all']['wer']}%")
        lines.append("")

    if e1:
        lines.append("## E1/E2 per-speaker (test)")
        lines.append("")
        if e2:
            lines.append("| speaker | cleft | age | E1 WER | E2 WER |")
            lines.append("|---|---|---|---|---|")
        else:
            lines.append("| speaker | cleft | age | E1 WER |")
            lines.append("|---|---|---|---|")
        for speaker in e1["per_speaker"]:
            profile = SPEAKER_PROFILE[speaker]
            row = f"| {speaker} | {profile[0]} | {profile[1]} | {e1['per_speaker'][speaker]['wer']}% |"
            if e2 and speaker in e2["per_speaker"]:
                row += f" {e2['per_speaker'][speaker]['wer']}% |"
            lines.append(row)
        lines.append("")

    if nw1:
        lines.append("## Nonwords (secondary metric)")
        lines.append("")
        lines.append(
            f"- E1: WER {nw1['wer_primary']['wer']}%, CER {nw1['cer_primary']['cer']}%, I={nw1['wer_primary']['I']} (lexicon bias: nonword 'dikoreksi' jadi kata nyata)"
        )
        if nw2:
            lines.append(
                f"- E2: WER {nw2['wer_primary']['wer']}%, CER {nw2['cer_primary']['cer']}%, I={nw2['wer_primary']['I']}"
            )
        lines.append("")

    if train_log:
        lines.append("## LoRA training curve (val WER)")
        lines.append("")
        lines.append("| epoch | train loss | val WER | sec |")
        lines.append("|---|---|---|---|")
        for entry in train_log["log"]:
            lines.append(
                f"| {entry['epoch']} | {entry['train_loss']} | {entry['val_wer']}% | {entry['epoch_sec']} |"
            )
        lines.append("")
        lines.append(
            f"Best val WER: {train_log['best_val_wer']}%. Config: r=16 alpha=32 dropout=0.05 q_proj+v_proj (enc+dec), lr 1e-4 AdamW linear warmup 20, batch 1 x accum 16, fp16 + grad checkpointing, 483 utts, seed 42. Trainable 1.77M/243.5M (0.73%)."
        )
        lines.append("")

    if error_analysis:
        summary = error_analysis["summary"]
        lines.append("## Error analysis")
        lines.append("")
        lines.append(
            f"- Improved: {summary['improved_utts']} utts | Regressed: {summary['regressed_utts']} | Unchanged: {summary['unchanged_utts']}"
        )
        lines.append("- Detail + contoh: reports/summary/M4_error_analysis.md")
        lines.append("")

    lines.append("## Limitations (wajib dikutip)")
    lines.append(
        "1. Reference = prompt text (intended), bukan verbatim transcription — WER mengasumsikan anak mengucapkan prompt persis; disfluency/pengulangan anak dihitung error"
    )
    lines.append(
        "2. Insertion E1/E2 sebagian = suara terapis/penguji yang terekam di audio klinis (bukan murni model error) — proof di FINDINGS.md F6.3"
    )
    lines.append(
        "3. Test 5 speaker / 1061 kata — interval kepercayaan lebar; per-speaker variabilitas besar (severity tak berlabel)"
    )
    lines.append(
        "4. Data anak berbahasa Inggris aksen Skotlandia (UltraSuite) — generalisasi ke populasi lain belum teruji"
    )
    lines.append(
        "5. Nonword WER tidak bermakna sebagai akurasi (lexicon bias Whisper); pakai CER + insertion count"
    )
    lines.append(
        "6. LoRA di 80 menit data: risiko overfit speaker train; mitigasi = speaker-disjoint split + val early stop"
    )
    lines.append(
        "7. Prompt set tertutup (46 wordlist + 14 sentence unik, diulang lintas speaker): E2 bisa mengenali prompt lintas speaker = generalisasi within-corpus, bukan open-vocabulary ASR. Bukti anti-memorization: nonword CER (materi tak pernah dilatih) turun 319%->145%"
    )
    lines.append(
        "8. Ortografi prompt meng-inflate WER: homophone nama (shaun->sean, stewarts->stuarts) dihitung substitution padahal fonetis benar — sebagian 'error' E1 adalah mismatch ejaan, bukan artikulasi"
    )
    lines.append("")
    lines.append("## Reproducibility")
    lines.append(
        "- Split frozen: reports/data_audit/split_manifest.json (v1.0, sha256 di dalam) · Quality flags: reports/data_audit/quality_flags.json · Normalizer: src/cleft_asr/normalization.py · Decoding: generation block di configs/default.yaml · Training: models/lora_cleft/train_config.json + train_log.json · License data CC BY-NC 4.0, cite Eshky et al. 2021 · Perintah lengkap: README.md"
    )
    lines.append("")
    lines.append("## Related work (verified via deep-research, detail FINDINGS.md F7)")
    lines.append(
        "- Whisper-small pretrained di CLP speech: WER 62.46% (arXiv 2609.03982) — E1 kita 49.25% searah"
    )
    lines.append(
        "- Fine-tune CLP: 62.46%->22.72% (2609.03982); severity-dependent residual (2608.00186)"
    )
    lines.append(
        "- Child speech gap ~1 order vs adult (2502.08587); MyST fine-tune -35% relative (2309.07927)"
    )
    lines.append(
        "- WER alone poor indicator di disordered speech; pertimbangkan semantic metric (2209.10591)"
    )
    lines.append(
        "- Tidak ditemukan prior work ASR di corpus UPX cleft = novelty studi ini"
    )

    output_path = PROJECT_ROOT / summary_dir / "FINAL_REPORT.md"
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"saved -> {summary_dir}/FINAL_REPORT.md")
    return output_path
