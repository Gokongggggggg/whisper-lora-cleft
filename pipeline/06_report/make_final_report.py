"""Generate reports/FINAL_REPORT.md from all eval JSONs + train log. Run after E2 eval."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "reports"


def load(p):
    f = R / p
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def main():
    b0 = load("eval_b0_small.en.json")
    e1 = load("eval_e1_small.en.json")
    e2 = load("eval_e1_lora.json")
    nw1 = load("eval_e1-nonword_small.en.json")
    nw2 = load("eval_e1-nonword_lora.json")
    tl = load("../models/lora_cleft/train_log.json") if (ROOT / "models/lora_cleft/train_log.json").exists() else None
    ea = load("error_analysis.json")

    md = ["# Model Track Final Report — LoRA Adaptation of Whisper small.en for Cleft Speech\n",
          "Date: 2026-11-30 · Protocol v1.1 (frozen) · Dataset: UltraSuite core-cleft (CC BY-NC 4.0), split v1.0\n",
          "## Experiment design",
          "| Cond | Model | Audio | Answers |",
          "|---|---|---|---|",
          "| B0 | whisper small.en pretrained | LibriSpeech test-clean (49 utts/1079w/26 spk) | sistem sehat? |",
          "| E1 | whisper small.en pretrained | UPX cleft frozen test (154 utts/1061w/5 spk) | seberapa besar gap? |",
          "| E2 | + LoRA r16 (train 21 spk, 483 utts) | test set IDENTIK E1 | adaptasi nutup berapa gap? |\n",
          "Protocol: anti-hallucination decoding (no_repeat_ngram=3, rep_penalty=1.2, max_new_tokens=80), custom normalizer (per-digit expansion), SNR<8dB excluded from primary (sensitivity = all utts), jiwer WER/CER.\n"]

    if b0 and e1:
        gap = round(e1["wer_primary"]["wer"] - b0["wer_primary"]["wer"], 2)
        md.append("## Headline results\n")
        md.append("| Cond | WER primary | CER | S | D | I | RTF |")
        md.append("|---|---|---|---|---|---|---|")
        for name, r in [("B0 clean", b0), ("E1 cleft pretrained", e1)] + ([("E2 cleft LoRA", e2)] if e2 else []):
            w = r["wer_primary"]
            md.append(f"| {name} | **{w['wer']}%** | {r['cer_primary']['cer'] if r.get('cer_primary') else '-'}% | {w['S']} | {w['D']} | {w['I']} | {r['rtf']} |")
        md.append(f"\n**Gap B0->E1 = {gap} poin absolut ({round(e1['wer_primary']['wer']/b0['wer_primary']['wer'],1)}x).**")
        if e2:
            d = round(e1["wer_primary"]["wer"] - e2["wer_primary"]["wer"], 2)
            closed = round(100 * d / gap, 1) if gap else 0
            md.append(f"**Delta E1->E2 = {d:+} poin** — LoRA menutup **{closed}%** dari gap B0->E1." if d > 0 else
                      f"**Delta E1->E2 = {d:+} poin** — LoRA tidak menutup gap (negative/no-change result, tetap valid).")
            md.append(f"E2 sensitivity (all utts): {e2['wer_all']['wer']}%")

    if e1:
        md.append("\n## E1/E2 per-speaker (test)\n| speaker | cleft | age | E1 WER |" + (" E2 WER |" if e2 else ""))
        md.append("|---|---|---|---|" + ("---|" if e2 else ""))
        meta = {"01M": ("BCLP", 10.4), "03F": ("UCLP", 5.8), "11M": ("CP", 4.4), "16M": ("UCLP", 9.3), "30F": ("CP", 7.4)}
        for s, w in e1["per_speaker"].items():
            row = f"| {s} | {meta[s][0]} | {meta[s][1]} | {w['wer']}% |"
            if e2 and s in e2["per_speaker"]:
                row += f" {e2['per_speaker'][s]['wer']}% |"
            md.append(row)

    if nw1:
        md.append("\n## Nonwords (secondary metric)\n")
        md.append(f"- E1: WER {nw1['wer_primary']['wer']}%, CER {nw1['cer_primary']['cer']}%, I={nw1['wer_primary']['I']} (lexicon bias: nonword 'dikoreksi' jadi kata nyata)")
        if nw2:
            md.append(f"- E2: WER {nw2['wer_primary']['wer']}%, CER {nw2['cer_primary']['cer']}%, I={nw2['wer_primary']['I']}")

    if tl:
        md.append("\n## LoRA training curve (val WER)\n| epoch | train loss | val WER | sec |")
        md.append("|---|---|---|---|")
        for e in tl["log"]:
            md.append(f"| {e['epoch']} | {e['train_loss']} | {e['val_wer']}% | {e['epoch_sec']} |")
        md.append(f"\nBest val WER: {tl['best_val_wer']}%. Config: r=16 alpha=32 dropout=0.05 q_proj+v_proj (enc+dec), lr 1e-4 AdamW linear warmup 20, batch 1 x accum 16, fp16 + grad checkpointing, 483 utts, seed 42. Trainable 1.77M/243.5M (0.73%).")

    if ea:
        s = ea["summary"]
        md.append(f"\n## Error analysis\n- Improved: {s['improved_utts']} utts | Regressed: {s['regressed_utts']} | Unchanged: {s['unchanged_utts']}")
        md.append(f"- Detail + contoh: reports/M4_error_analysis.md")

    md.append("\n## Limitations (wajib dikutip)")
    md.append("1. Reference = prompt text (intended), bukan verbatim transcription — WER mengasumsikan anak mengucapkan prompt persis; disfluency/pengulangan anak dihitung error")
    md.append("2. Insertion E1/E2 sebagian = suara terapis/penguji yang terekam di audio klinis (bukan murni model error) — proof di FINDINGS.md F6.3")
    md.append("3. Test 5 speaker / 1061 kata — interval kepercayaan lebar; per-speaker variabilitas besar (severity tak berlabel)")
    md.append("4. Data anak berbahasa Inggris aksen Skotlandia (UltraSuite) — generalisasi ke populasi lain belum teruji")
    md.append("5. Nonword WER tidak bermakna sebagai akurasi (lexicon bias Whisper); pakai CER + insertion count")
    md.append("6. LoRA di 80 menit data: risiko overfit speaker train; mitigasi = speaker-disjoint split + val early stop")
    md.append("7. Prompt set tertutup (46 wordlist + 14 sentence unik, diulang lintas speaker): E2 bisa mengenali prompt lintas speaker = generalisasi within-corpus, bukan open-vocabulary ASR. Bukti anti-memorization: nonword CER (materi tak pernah dilatih) turun 319%->145%")
    md.append("8. Ortografi prompt meng-inflate WER: homophone nama (shaun->sean, stewarts->stuarts) dihitung substitution padahal fonetis benar — sebagian 'error' E1 adalah mismatch ejaan, bukan artikulasi")
    md.append("\n## Reproducibility\n- Split frozen: reports/split_manifest.json (v1.0, sha256 di dalam) · Quality flags: reports/quality_flags.json · Normalizer: pipeline/common/normalization.py · Decoding: GEN_KWARGS di pipeline/common/eval_whisper.py · Training: models/lora_cleft/train_config.json + train_log.json · License data CC BY-NC 4.0, cite Eshky et al. 2021 · Perintah lengkap: README.md")
    md.append("\n## Related work (verified via deep-research, detail FINDINGS.md F7)\n- Whisper-small pretrained di CLP speech: WER 62.46% (arXiv 2609.03982) — E1 kita 49.25% searah\n- Fine-tune CLP: 62.46%->22.72% (2609.03982); severity-dependent residual (2608.00186)\n- Child speech gap ~1 order vs adult (2502.08587); MyST fine-tune -35% relative (2309.07927)\n- WER alone poor indicator di disordered speech; pertimbangkan semantic metric (2209.10591)\n- Tidak ditemukan prior work ASR di corpus UPX cleft = novelty studi ini")

    (R / "FINAL_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print("saved -> reports/FINAL_REPORT.md")


if __name__ == "__main__":
    main()
