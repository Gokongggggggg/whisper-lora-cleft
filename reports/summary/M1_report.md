# M1 Report — UPX Cleft Dataset Inventory & Frozen Split

Date: 2026-11-29 · Dataset: UltraSuite core-cleft (CC BY-NC 4.0) · manifest: reports/split_manifest.json (v1.0, sha256 inside)

## Download
- core-cleft wav+txt only (ultrasound excluded): 1441 wav + 1441 txt, 625 MB, 29 speakers — no missing/unreadable files
- labels-cleft: 291 SLT TextGrids covering 21/29 speakers (secondary asset for error analysis)
- License: **CC BY-NC 4.0**; cite Eshky et al. (2021)

## Prompt types (decoded from data)
| Letter | Utts | Content | Role |
|---|---|---|---|
| A | 303 | real-word wordlists (46 unique) | primary |
| B | 576 | nonwords, 1 word each (18 unique) | secondary |
| C | 470 | real-word sentences (14 unique) | primary |
| E | 92 | swallow tasks — not transcription targets | **excluded** |

Primary (A+C): 773 utts / 5,229 words / ~114 min total.

## Speaker data volume
- Typical speaker: ~30 primary utts / ~200 words
- Sparse (train-only): 19F (4 utts/27w), 26M (2/11), 32M (2/11), 34M (5/37), 05M (13/89)
- 01M & 14F have extra Therapy sessions → eval speakers use Assessment only; Therapy audio added to train only
- Audio: 22.05 kHz mono 16-bit; some wavs contain long leading/trailing silence (known UltraSuite artifact)

## Frozen split (v1.0) — decided from inventory before any eval
| Split | Speakers | Primary utts | Primary words | Nonword utts |
|---|---|---|---|---|
| train | 21 | 486 | 3325 | 400 |
| val | 3 (09M, 12F, 14F) | 95 | 638 | 67 |
| test | 5 (01M, 03F, 11M, 16M, 30F) | 154 | **1061** ✅ | 108 |

Test coverage: BCLP (01M, 10.4y), UCLP (03F 5.8y, 16M 9.3y), CP (11M 4.4y, 30F 7.4y) — all 3 cleft types, ages 4.4–10.4.

## Noise / SNR audit
Method: per-utterance SNR estimate = p90(frame dB) − p10(frame dB), 23 ms frames. Full data: reports/snr_audit.json.

- Median SNR across 1310 analyzed utts: 24.9 dB (p5 = 14.8)
- Noisy speaker (test): **03F** median 13.7 dB — kept in test (UCLP coverage); its 5 worst utts are all nonwords
- Noisy speaker (train): **05M** median 9.4 dB — train-only, no eval impact
- Session-start artifacts: 30F-001A (1.2 dB), 14F-001A (0.8 dB), 09M-025A (0.8 dB)
- **Rule (frozen): SNR < 8 dB → excluded from primary metrics**, reported in sensitivity analysis (all-utts WER). 15 utts flagged (6 test, 5 val, 4 train); primary-metric impact on test = 1 utt (30F-001A).
- No denoising applied — keeps B0/E1/E2 comparison clean; identical preprocessing across conditions.

## Decisions locked
1. Base model: whisper small.en (train on Colab T4, infer local RTX 4050)
2. Nonwords (B): secondary metric only, never merged into primary WER
3. E (swallow): fully excluded
4. Sparse speakers: train-only
5. Quality flag rule above (SNR < 8 dB)

## Next (M2)
- B0: small.en on clean English baseline (LibriSpeech sample)
- E1: small.en on frozen test split (primary + nonword + per-speaker breakdown)
