# LoRA Adaptation of Whisper for Cleft Speech — Model Track

Eksperimen **model-track only** (bukan aplikasi): mengukur gap WER Whisper pretrained antara clean speech dan cleft speech anak (UPX/UltraSuite), lalu menutup gap itu dengan LoRA fine-tuning. UI/streaming/deployment = PRD terpisah.

**Hasil headline** (frozen test set identik, 5 speaker / 1061 kata):

| Kondisi | Model | WER | CER |
|---|---|---|---|
| B0 | whisper small.en, LibriSpeech test-clean | 3.89% | 2.17% |
| E1 | whisper small.en, cleft test | 49.25% | 37.69% |
| **E2** | **+ LoRA r16 (0.73% params)** | **13.25%** | **9.69%** |

LoRA menutup **79.3%** gap B0→E1. Detail + limitations: [`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md).

## Struktur project

Satu stage pipeline = satu folder bernomor di `pipeline/`, isinya .py stage itu. Jalanin berurutan 01→06, atau pakai orchestrator.

```
├── README.md
├── pipeline/
│   ├── run_pipeline.py       # orchestrator semua stage (idempotent)
│   ├── common/               # dipakai lintas stage
│   │   ├── normalization.py  # text normalizer protocol v1.1
│   │   └── eval_whisper.py   # core evaluator (b0/e1/e1-nonword, model apa pun)
│   ├── 01_data_prep/         # M1: inventory.py → make_split.py → noise_analysis.py
│   ├── 02_preprocess/        # trim_silence.py, build_b0.py, package_colab.py
│   ├── 03_eval_pretrained/   # M2: run_evals.py (B0 + E1 + E1-nonword)
│   ├── 04_train/             # M3: train_lora.py, merge_adapter.py
│   ├── 05_eval_lora/         # M3: run_evals.py (E2 di test set identik)
│   └── 06_report/            # M4: error_analysis.py, make_final_report.py
├── data/
│   ├── core-cleft/           # dataset UPX mentah: wav+txt, 29 speaker (rsync UltraSuite)
│   ├── labels-cleft/         # 291 TextGrid transkripsi manual SLT (aset error analysis)
│   ├── librispeech/          # test-clean (baseline B0, re-download dari openslr.org/resources/12)
│   └── processed/            # wav hasil trim silence (dipakai semua eval/train)
├── models/
│   ├── lora_cleft/           # adapter LoRA terbaik (val WER 32.8%, epoch 5) + train_config/log
│   └── whisper-small.en-cleft-lora/   # model merged buat inference E2 (regenerate: 04_train/merge_adapter.py)
├── notebooks/
│   └── colab_train_eval.ipynb  # runner Colab (eval pakai adapter / retrain dari nol)
└── reports/                  # SEMUA bukti & hasil (lihat bawah)
```

### reports/ (arsip bukti — jangan dihapus/dipindah)

| File | Isi |
|---|---|
| `FINAL_REPORT.md` | report lengkap: desain, hasil, limitations, related work |
| `FINDINGS.md` | living log F1–F9: semua temuan + bukti + keputusan (compaction-safe) |
| `M1_report.md` | inventory dataset + alasan split |
| `M4_error_analysis.md` | 10 improvement terbesar, 7 regresi, pola substitusi |
| `split_manifest.json` | **split FROZEN v1.0** (+sha256) — jangan diubah setelah eval |
| `quality_flags.json` | rule SNR<8dB + 15 utt yang di-flag |
| `inventory.csv`, `snr_audit.json`, `preprocess_log.json`, `b0_manifest.json` | audit trail M1/M2 |
| `eval_*.json` | hasil mentah per kondisi (b0/e1/e1-nonword × small.en/lora) |
| `error_analysis.json` | data per-utterance E1 vs E2 |

## Pipeline & reproduce

**Orchestrator:** `pipeline/run_pipeline.py` — 6 stage berurutan, otomatis skip stage yang output-nya udah ada.

```
data ──► preprocess ──► eval_base ──► train ──► eval_e2 ──► report
(01)      (02)           (03 B0+E1)    (04 LoRA)  (05 E2)     (06)
```

```bash
python pipeline/run_pipeline.py                # semua stage (idempotent — skip yang done)
python pipeline/run_pipeline.py --list         # status tiap stage
python pipeline/run_pipeline.py --from train   # lanjut dari stage tertentu
python pipeline/run_pipeline.py --only eval_e2
python pipeline/run_pipeline.py --force        # rerun semua dari nol
```

Atau manual per-stage (urutan folder = urutan jalan; semua command dari root project):

```bash
# 01 — data prep (setelah download core-cleft & labels-cleft via rsync, lihat bawah)
python pipeline/01_data_prep/inventory.py          # statistik per speaker → reports/inventory.csv
python pipeline/01_data_prep/make_split.py         # split FROZEN → reports/split_manifest.json
python pipeline/01_data_prep/noise_analysis.py     # SNR audit → snr_audit.json + quality_flags.json

# 02 — preprocess
python pipeline/02_preprocess/trim_silence.py      # → data/processed/cleft/
python pipeline/02_preprocess/build_b0.py          # subset LibriSpeech → data/processed/librispeech/
python pipeline/02_preprocess/package_colab.py     # (opsional) → colab_bundle.zip

# 03 — eval pretrained (B0 + E1 + E1-nonword)
python pipeline/03_eval_pretrained/run_evals.py

# 04 — LoRA training (lokal RTX 4050 6GB bisa; atau Colab via notebooks/)
python pipeline/04_train/train_lora.py --epochs 6 --r 16 --lr 1e-4
python pipeline/04_train/merge_adapter.py --out models/whisper-small.en-cleft-lora

# 05 — eval E2 (test set IDENTIK E1)
python pipeline/05_eval_lora/run_evals.py

# 06 — error analysis + report final
python pipeline/06_report/error_analysis.py
python pipeline/06_report/make_final_report.py     # → reports/FINAL_REPORT.md
```

Download data mentah (butuh rsync; di Windows pakai WSL):

```bash
rsync -a --include='*/' --include='*.wav' --include='*.txt' --exclude='*' \
  ultrasuite-rsync.inf.ed.ac.uk::ultrasuite/core-cleft data/
rsync -a ultrasuite-rsync.inf.ed.ac.uk::ultrasuite/labels-cleft data/
curl -L -o data/librispeech/test-clean.tar.gz https://www.openslr.org/resources/12/test-clean.tar.gz
tar -xzf data/librispeech/test-clean.tar.gz -C data/librispeech
```

## Keputusan protokol (frozen — alasan detail di `reports/FINDINGS.md`)

- **Protocol v1.1**: anti-hallucination decoding (`no_repeat_ngram_size=3, repetition_penalty=1.2, max_new_tokens=80`) + custom normalizer (`pipeline/common/normalization.py`, per-digit expansion). Berlaku identik B0/E1/E2. Tanpa ini E1 = 330% WER karena repetition loop Whisper di audio anak.
- **Prompt types**: A (wordlist) + C (sentence) = primary; B (nonword) = metric sekunder (lexicon bias Whisper); E (swallow task) = excluded.
- **Noise**: SNR < 8 dB → exclude dari primary, lapor di sensitivity. Tanpa denoising — preprocessing identik semua kondisi.
- **Split by speaker** (bukan utterance): train 21 / val 3 / test 5, cover 3 cleft type, umur 4.4–10.4. Speaker sparse train-only; sesi Therapy train-only.
- **Metrics**: jiwer WER (primary), CER (secondary), S/D/I breakdown, per-speaker, RTF sanity check.

## Environment

- Python 3.13, `torch 2.7.1+cu118` (RTX 4050 6GB verified), `transformers 5.9.0`, `peft`, `jiwer`, `datasets`, `librosa`, `soundfile`, `noisereduce`
- Training LoRA muat di 6GB: batch 1 × grad-accum 16, fp16 + gradient checkpointing (~150–220 s/epoch)
- Gotcha transformers 5.x tercatat di FINDINGS.md F8 (normalizer API, english-only model nolak `language` kwarg, fp16 input cast)

## Data & lisensi

- Dataset: UltraSuite **core-cleft** — © Kontributor UltraSuite, **CC BY-NC 4.0** (non-commercial). Cite: Eshky, A., Cleland, J., Ribeiro, M.S., Richmond, K., Renals, S. (2021). *Automatic audiovisual synchronisation for ultrasound tongue imaging.*
- Baseline clean: LibriSpeech test-clean (CC BY 4.0).
- Reference = **prompt text (intended transcript)**, bukan verbatim — limitation utama WER di corpus ini.
