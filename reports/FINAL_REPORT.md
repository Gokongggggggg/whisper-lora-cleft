# Model Track Final Report — LoRA Adaptation of Whisper small.en for Cleft Speech

Date: 2026-11-30 · Protocol v1.1 (frozen) · Dataset: UltraSuite core-cleft (CC BY-NC 4.0), split v1.0

## Experiment design
| Cond | Model | Audio | Answers |
|---|---|---|---|
| B0 | whisper small.en pretrained | LibriSpeech test-clean (49 utts/1079w/26 spk) | sistem sehat? |
| E1 | whisper small.en pretrained | UPX cleft frozen test (154 utts/1061w/5 spk) | seberapa besar gap? |
| E2 | + LoRA r16 (train 21 spk, 483 utts) | test set IDENTIK E1 | adaptasi nutup berapa gap? |

Protocol: anti-hallucination decoding (no_repeat_ngram=3, rep_penalty=1.2, max_new_tokens=80), custom normalizer (per-digit expansion), SNR<8dB excluded from primary (sensitivity = all utts), jiwer WER/CER.

## Headline results

| Cond | WER primary | CER | S | D | I | RTF |
|---|---|---|---|---|---|---|
| B0 clean | **3.89%** | 2.17% | 25 | 12 | 5 | 0.203 |
| E1 cleft pretrained | **49.25%** | 37.69% | 267 | 33 | 224 | 0.13 |
| E2 cleft LoRA | **13.25%** | 9.69% | 103 | 29 | 9 | 0.039 |

**Gap B0->E1 = 45.36 poin absolut (12.7x).**
**Delta E1->E2 = +36.0 poin** — LoRA menutup **79.4%** dari gap B0->E1.
E2 sensitivity (all utts): 13.5%

## E1/E2 per-speaker (test)
| speaker | cleft | age | E1 WER | E2 WER |
|---|---|---|---|---|
| 01M | BCLP | 10.4 | 77.03% | 40.09% |
| 03F | UCLP | 5.8 | 33.8% | 11.74% |
| 11M | CP | 4.4 | 82.03% | 11.98% |
| 16M | UCLP | 9.3 | 23.08% | 0.48% |
| 30F | CP | 7.4 | 26.96% | 0.0% |

## Nonwords (secondary metric)

- E1: WER 303.88%, CER 319.39%, I=239 (lexicon bias: nonword 'dikoreksi' jadi kata nyata)
- E2: WER 207.77%, CER 145.15%, I=116

## LoRA training curve (val WER)
| epoch | train loss | val WER | sec |
|---|---|---|---|
| 1 | 3.1709 | 83.12% | 217.6 |
| 2 | 1.5707 | 51.75% | 155.4 |
| 3 | 0.3382 | 48.25% | 158.8 |
| 4 | 0.199 | 35.99% | 153.5 |
| 5 | 0.1492 | 32.8% | 149.1 |
| 6 | 0.13 | 35.99% | 160.8 |

Best val WER: 32.8%. Config: r=16 alpha=32 dropout=0.05 q_proj+v_proj (enc+dec), lr 1e-4 AdamW linear warmup 20, batch 1 x accum 16, fp16 + grad checkpointing, 483 utts, seed 42. Trainable 1.77M/243.5M (0.73%).

## Error analysis
- Improved: 100 utts | Regressed: 7 | Unchanged: 47
- Detail + contoh: reports/M4_error_analysis.md

## Limitations (wajib dikutip)
1. Reference = prompt text (intended), bukan verbatim transcription — WER mengasumsikan anak mengucapkan prompt persis; disfluency/pengulangan anak dihitung error
2. Insertion E1/E2 sebagian = suara terapis/penguji yang terekam di audio klinis (bukan murni model error) — proof di FINDINGS.md F6.3
3. Test 5 speaker / 1061 kata — interval kepercayaan lebar; per-speaker variabilitas besar (severity tak berlabel)
4. Data anak berbahasa Inggris aksen Skotlandia (UltraSuite) — generalisasi ke populasi lain belum teruji
5. Nonword WER tidak bermakna sebagai akurasi (lexicon bias Whisper); pakai CER + insertion count
6. LoRA di 80 menit data: risiko overfit speaker train; mitigasi = speaker-disjoint split + val early stop
7. Prompt set tertutup (46 wordlist + 14 sentence unik, diulang lintas speaker): E2 bisa mengenali prompt lintas speaker = generalisasi within-corpus, bukan open-vocabulary ASR. Bukti anti-memorization: nonword CER (materi tak pernah dilatih) turun 319%->145%
8. Ortografi prompt meng-inflate WER: homophone nama (shaun->sean, stewarts->stuarts) dihitung substitution padahal fonetis benar — sebagian 'error' E1 adalah mismatch ejaan, bukan artikulasi

## Reproducibility
- Split frozen: reports/split_manifest.json (v1.0, sha256 di dalam) · Quality flags: reports/quality_flags.json · Normalizer: pipeline/common/normalization.py · Decoding: GEN_KWARGS di pipeline/common/eval_whisper.py · Training: models/lora_cleft/train_config.json + train_log.json · License data CC BY-NC 4.0, cite Eshky et al. 2021 · Perintah lengkap: README.md

## Related work (verified via deep-research, detail FINDINGS.md F7)
- Whisper-small pretrained di CLP speech: WER 62.46% (arXiv 2609.03982) — E1 kita 49.25% searah
- Fine-tune CLP: 62.46%->22.72% (2609.03982); severity-dependent residual (2608.00186)
- Child speech gap ~1 order vs adult (2502.08587); MyST fine-tune -35% relative (2309.07927)
- WER alone poor indicator di disordered speech; pertimbangkan semantic metric (2209.10591)
- Tidak ditemukan prior work ASR di corpus UPX cleft = novelty studi ini