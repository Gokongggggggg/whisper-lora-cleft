# LoRA Adaptation of Whisper for Cleft Speech

Studi **model-track** (bukan aplikasi): mengukur seberapa besar gap akurasi ASR umum pada suara anak dengan *cleft lip and palate* (CLP), dan seberapa banyak gap itu bisa ditutup dengan LoRA fine-tuning pada data klinis kecil (~80 menit, 29 anak). UI/streaming/deployment berada di luar scope (PRD terpisah).

---

## 1. Hasil utama (TL;DR)

Test set frozen yang **identik** untuk semua kondisi (5 speaker tak terlihat saat training, 1061 kata):

| Kondisi | Model | Audio | WER | CER |
|---|---|---|---|---|
| **B0** | Whisper `small.en` pretrained | LibriSpeech test-clean (dewasa, bersih) | **3.89%** | 2.17% |
| **E1** | Whisper `small.en` pretrained | UPX cleft test (anak CLP) | **49.25%** | 37.69% |
| **E2** | Whisper `small.en` + **LoRA r16** | UPX cleft test (identik E1) | **13.25%** | 9.69% |

- **Gap B0→E1 = 45.4 poin absolut (12.7×)** — ASR umum yang nyaris sempurna di clean speech jatuh ke ~50% WER di cleft speech.
- **LoRA menutup 79.4% gap tersebut** (E1→E2: −36.0 poin, −73% relative) dengan hanya **1.77M parameter trainable (0.73%)**.
- Per-utterance: **100 membaik / 7 memburuk / 47 tetap** (mayoritas "tetap" sudah 0% sejak E1).

---

## 2. Masalah & motivasi

Anak dengan cleft lip and palate (CLP) punya karakteristik artikulasi yang berbeda (hipernasalitas, konsonan lemah, kompensasi glotal). ASR umum dilatih di suara dewasa tipikal → gagal mengenali suara mereka. Untuk teknologi bantu terapi wicara (misal latihan pengucapan dengan feedback ASR), perlu diketahui:

1. **G1**: Seberapa besar gap WER antara clean speech dan cleft speech pada model pretrained?
2. **G2**: Bisakah adaptasi murah (LoRA, bukan full fine-tune) menutup gap itu secara signifikan?
3. **G3**: Bagaimana pola error berubah sebelum vs sesudah adaptasi?

Novelty: dari penelusuran literatur terverifikasi (20 claims, lihat §8), **tidak ditemukan prior work yang memakai corpus UltraSuite/UPX cleft untuk evaluasi ASR** — studi ini yang pertama sejauh yang terdokumentasi.

---

## 3. Data

### 3.1 UPX Cleft (UltraSuite core-cleft)
- 29 anak berbahasa Inggris (aksen Skotlandia), umur 3.4–10.8 tahun, 3 tipe cleft: CP / UCLP / BCLP
- Direkam SLT di lingkungan rumah sakit; tiap utterance = wav (22.05kHz mono 16-bit) + prompt text
- **Lisensi CC BY-NC 4.0** (non-commercial) — data TIDAK didistribusikan via git; download via rsync (lihat §9)

Prompt types (didekode dari data — dokumentasi resmi tidak merinci):

| Tipe | Jumlah | Isi | Peran dalam eksperimen |
|---|---|---|---|
| A | 303 utt | wordlist kata nyata (46 prompt unik, termasuk counting "1 2 3…10") | **primary** |
| B | 576 utt | **nonwords** 1 kata (18 unik: acha, afa, aka, …) | secondary (lihat §6.3) |
| C | 470 utt | kalimat kata nyata (14 unik, mis. "Funny Shaun is washing a dirty dish") | **primary** |
| E | 92 utt | tugas menelan ("swallow cor beg") — bukan target transkripsi | **excluded** |

Bonus: `labels-cleft` = 291 TextGrid transkripsi manual SLT (21/29 speaker) — aset untuk error analysis lanjutan.

### 3.2 Split (FROZEN v1.0 — `reports/data_audit/split_manifest.json`, sha256 di dalam file)

Split **by speaker** (bukan by utterance) → tidak ada speaker leakage:

| Split | Speakers | Primary utts | Primary words | Nonword utts |
|---|---|---|---|---|
| train | 21 | 486 | 3,325 | 400 |
| val | 3 (09M, 12F, 14F) | 95 | 638 | 67 |
| test | 5 (01M, 03F, 11M, 16M, 30F) | 154 | **1,061** | 108 |

- Test meng-cover **ketiga tipe cleft** (BCLP 01M · UCLP 03F, 16M · CP 11M, 30F) dan rentang umur 4.4–10.4 tahun.
- Speaker dengan data sangat tipis (19F: 4 utt, 26M: 2, 32M: 2, 34M: 5, 05M: 13) → **train-only**, tidak layak jadi test.
- Sesi Therapy (hanya ada di 01M, 14F) → train-only; semua evaluasi pakai sesi Assessment saja.
- Split dibekukan **sebelum** evaluasi apa pun dijalankan.

### 3.3 Baseline clean (B0)
LibriSpeech test-clean, subset 49 utt / 1,079 kata / 26 speaker (seed 42) — word-budget disamakan dengan test cleft (1,061 kata) agar perbandingan gap apple-to-apple.

### 3.4 Quality control (noise)
- Audit SNR semua 1,310 utt (estimasi: p90−p10 frame-RMS dB, frame 23ms) → `reports/data_audit/snr_audit.json`
- Median SNR 24.9 dB (mayoritas bersih). Pengecualian: speaker 03F median 13.7 dB (recording noisy), 05M 9.4 dB (train-only), 3 utt artifact awal-sesi (~1 dB)
- **Rule (frozen)**: SNR < 8 dB → excluded dari metric primary, tetap dihitung di sensitivity analysis (all-utts). 15 utt ke-flag; dampak di test primary hanya 1 utt.
- **Tanpa denoising** — preprocessing (trim silence) identik untuk semua kondisi agar perbandingan B0/E1/E2 tetap bersih.

---

## 4. Metode

### 4.1 Model & LoRA
- Base: **Whisper `small.en`** (243.5M params)
- LoRA (PEFT): r=16, alpha=32, dropout=0.05, target `q_proj`+`v_proj` di attention **encoder+decoder** → **1,769,472 params trainable (0.73%)**
- Training: AdamW lr 1e-4, linear schedule + warmup 20 steps, batch 1 × grad-accum 16 (efektif 16), fp16 + gradient checkpointing → **muat di RTX 4050 6GB laptop** (~150–220 s/epoch)
- Data latih: 483 primary utts dari 21 speaker train (utt ber-SNR rendah di-exclude); nonwords TIDAK dipakai latihan
- Early stopping di **val WER** (3 speaker yang tak terlihat)

Kurva training (bukti: `models/lora_cleft/train_log.json`):

| Epoch | Train loss | Val WER |
|---|---|---|
| 1 | 3.17 | 83.12% |
| 2 | 1.57 | 51.75% |
| 3 | 0.34 | 48.25% |
| 4 | 0.20 | 35.99% |
| 5 | 0.15 | **32.80%** ← best |
| 6 | 0.13 | 35.99% (naik → overfit mulai, early stop pakai checkpoint epoch 5) |

### 4.2 Protokol evaluasi (v1.1, FROZEN — identik untuk B0/E1/E2)

Dua komponen kritis yang ditemukan lewat eksperimen (tanpa ini E1 = 330% WER, lihat §6.2):

1. **Anti-hallucination decoding**: `no_repeat_ngram_size=3, repetition_penalty=1.2, max_new_tokens=80` — Whisper rawan repetition-loop di audio anak yang pelan/mumbling.
2. **Custom text normalizer** (`src/cleft_asr/normalization.py`): lowercase → strip punctuation → **per-digit expansion** ("1 2 3" ≡ "123" ≡ "one two three" → semuanya "one two three") → buang filler (uh/um/hmm) → collapse spaces.
   - Menggantikan `EnglishTextNormalizer` bawaan Whisper yang meng-collapse deretan angka jadi digit concat ("one two three"→"123") — asimetrik dan fatal untuk counting-prompt tipe A.

Metrik: **WER** (jiwer, primary), **CER** (secondary), breakdown S/D/I, per-speaker, RTF (sanity check). Normalisasi diterapkan identik ke reference dan hypothesis di semua kondisi.

### 4.3 Desain eksperimen

| Kond | Model | Audio | Menjawab |
|---|---|---|---|
| B0 | pretrained | clean (LibriSpeech) | sistem normal sebagus apa? |
| E1 | pretrained | cleft test | gap-nya seberapa besar? |
| E2 | LoRA-merged | cleft test (**identik E1**) | adaptasi menutup berapa % gap? |

---

## 5. Hasil lengkap

### 5.1 Headline

| Kond | WER primary | WER all-utts (sensitivitas) | CER | S | D | I | RTF |
|---|---|---|---|---|---|---|---|
| B0 clean | **3.89%** | 3.89% | 2.17% | 25 | 12 | 5 | 0.203 |
| E1 cleft pretrained | **49.25%** | 49.39% | 37.69% | 267 | 33 | 224 | 0.130 |
| E2 cleft LoRA | **13.25%** | 13.50% | 9.69% | 103 | 29 | 9 | 0.039 |

Sensitivity analysis (mengikutkan utt ber-SNR rendah) mengubah WER < 0.15 poin → rule exclusion tidak mengemudi hasil.

### 5.2 Per-speaker (test)

| Speaker | Cleft | Umur | E1 WER | E2 WER | Δ |
|---|---|---|---|---|---|
| 01M | BCLP | 10.4 | 77.03% | 40.09% | −36.9 |
| 03F | UCLP | 5.8 | 33.80% | 11.74% | −22.1 |
| 11M | CP | 4.4 | 82.03% | 11.98% | **−70.1** |
| 16M | UCLP | 9.3 | 23.08% | 0.48% | −22.6 |
| 30F | CP | 7.4 | 26.96% | 0.00% | −27.0 |

- Semua speaker membaik. Gain terbesar di speaker terberat (11M: 82→12%).
- 01M (BCLP, bilateral = biasanya paling berat) tetap tertinggi pasca-adaptasi (40%) → konsisten literatur bahwa severe CLP residual-nya tinggi (arXiv 2608.00186: severe 52% bahkan setelah full fine-tune).
- Variabilitas antar-speaker E1 (23–82%) = proxy severity yang tidak berlabel di corpus ini.

### 5.3 Nonwords — bukti adaptasi akustik, bukan hafalan

Nonwords (acha, afa, aka, …) **tidak pernah dilatih**. Kalau E2 cuma "menghafal prompt", nonword tidak akan membaik:

| | WER | CER | Insertions |
|---|---|---|---|
| E1 (pretrained) | 303.88% | 319.39% | 239 |
| E2 (LoRA) | 207.77% | **145.15%** | 116 |

- CER nonword turun >50% → adaptasi akustik general ke materi yang tak pernah dilihat.
- WER nonword >100% di kedua kondisi = **lexicon bias Whisper**: nonword "dikoreksi" jadi kata nyata (mis. "acha"→"a cha…"). Karena itu nonword WER tidak dibaca sebagai akurasi, hanya CER + insertion count (keputusan protokol sejak awal, §4.2).

### 5.4 Error analysis (E1 → E2, detail: `reports/summary/M4_error_analysis.md`)

**100 utt membaik · 7 memburuk · 47 tetap.** Contoh before/after:

```
03F-Assessment-034C   (WER 271% → 0%)
  ref: funny shaun is washing a dirty dish
  E1 : youre too quick funny sean is washing a dirty dish you try it
       without me funny sean is washing the dirty dish your turn okay
  E2 : funny shaun is washing a dirty dish

30F-Assessment-029A   (WER 225% → 0%)
  ref: a can a cheer a shock a sack
  E1 : a can a cheer a shulk a sack a can a cheer a shulk a snack
       and a sack at the end sack good girl
  E2 : a can a cheer a shock a sack
```

Pola yang terlihat:
- **Insertion collapse 224 → 9.** Sumber insertion E1 sebagian besar adalah *suara terapis/penguji yang ikut terekam* ("good girl", "your turn", "lets try that one again") + pengulangan anak — audio klinis memang berisi lebih dari sekadar prompt. Model LoRA belajar boundary prompt sehingga berhenti mentranskrip suara latar.
- Substitusi E1 didominasi dua kelas: (a) *homophone spelling* (shaun→sean, stewarts→stuarts) — ortografi prompt, bukan salah dengar; (b) *konsonan khas cleft* (sock→got, chap→chat, tore→tour).
- Sisa error E2 = konsonan artikulasi nyata (tore→core, sam→stand, bus→grass, sock→scot) — error yang memang mencerminkan produksi bicara anak, bukan kegagalan model.
- 7 regresi semuanya minor (delta kecil), tidak ada pola sistemik.

---

## 6. Diskusi

### 6.1 Konteks literatur (deep-research: 102 agent, 20 klaim terverifikasi — detail `reports/summary/FINDINGS.md` F7)

| Temuan kami | Pembanding terverifikasi |
|---|---|
| E1 = 49.25% | Whisper-small pretrained di CLP: pooled WER 62.46% (arXiv 2609.03982) |
| E2 = 13.25% (−73% rel) | Severity-aware FT CLP: 62.46→22.72% (2609.03982); MyST child-speech FT: −35% rel (2309.07927) |
| B0 = 3.89% | LibriSpeech SOTA <2–4%; child speech zero-shot 18–26% (2502.08587) |
| LoRA di data 80 mnt | Prior work menolak 2.2 jam/60 speaker sebagai "too small" untuk full FT (2502.08587) → pilihan LoRA tepat skala |

Gain kami (−36 poin) berada di ujung atas rentang literatur, dengan catatan desain kami lebih "mudah" (closed prompt set, lihat limitation).

### 6.2 Temuan metodologis: hallucination Whisper di audio anak

Run pertama tanpa protokol v1.1 menghasilkan **E1 = 330% WER** (I=3,283 pada 1,061 kata) — bukan karena cleft speech-nya, tapi **repetition-loop hallucination** Whisper di audio pelan/mumbling (bukti ekstrem: ref 1 kata → hipotesis "fine" ×446). Ini jebakan yang harus diantisipasi siapa pun yang mengevaluasi Whisper di audio anak/klinis: selalu pakai decoding constraint + inspeksi hipotesis terpanjang sebelum mempercayai angka WER.

### 6.3 Limitations (jujur — wajib dikutip bila memakai hasil ini)

1. **Reference = prompt text (intended transcript)**, bukan transkripsi verbatim. WER mengasumsikan anak mengucapkan prompt persis; disfluency/pengulangan anak dihitung error.
2. **Closed prompt set**: hanya 60 prompt unik (46 A + 14 C) yang diulang lintas speaker. E2 sebagian mencerminkan kemampuan mengenali prompt lintas speaker = generalisasi *within-corpus*, bukan open-vocabulary ASR. Bukti penyeimbang: nonword (materi tak dilihat) tetap membaik signifikan (§5.3).
3. **Insertion E1 sebagian = suara terapis** yang terekam di audio klinis → WER E1 sedikit overestimate gap artikulasi murni. Protokol tetap frozen (E2 mendengar audio identik → perbandingan fair).
4. **Ortografi prompt meng-inflate WER**: homophone (shaun→sean) dihitung substitution padahal fonetis benar.
5. **Test kecil**: 5 speaker / 1,061 kata → interval kepercayaan lebar; severity tidak berlabel resmi (hanya proxy per-speaker WER).
6. **Populasi spesifik**: anak aksen Skotlandia 3–11 tahun; generalisasi ke populasi/bahasa lain belum teruji.
7. **Overfit speaker train** adalah risiko nyata di 80 menit data; mitigasi: speaker-disjoint split + val early stopping (kurva epoch 6 menunjukkan mekanisme ini bekerja).
8. WER alone adalah indikator utilitas yang lemah di error-rate tinggi khas disordered speech (arXiv 2209.10591) — CER + S/D/I + error analysis kualitatif disertakan sebagai pelengkap.

---

## 7. Struktur project

Layout ML-engineering standar: config terpusat, logic di package `src/`, entry point CLI tipis di `scripts/`. Satu stage = satu script bernomor.

```
├── README.md
├── configs/
│   └── default.yaml          # SEMUA konstanta: paths, split, SNR threshold, LoRA hyperparams, generation constraints, seed
├── requirements.txt          # versi terpin (tested: Python 3.13, CUDA 11.8)
├── src/cleft_asr/            # core library
│   ├── config.py             # YAML loader + path resolver
│   ├── normalization.py      # text normalizer protocol v1.1 (JANGAN diubah — frozen)
│   ├── data.py               # inventory, split manifest, SNR audit, quality flags
│   ├── preprocess.py         # trim silence + B0 subset builder
│   ├── modeling.py           # Whisper loading, LoRA setup, training loop, merge
│   ├── evaluate.py           # evaluator terpadu (mode: b0/e1/e1-nonword/e2/e2-nonword)
│   └── analysis.py           # error analysis + FINAL_REPORT generator
├── scripts/                  # CLI entry points (argparse + --config)
│   ├── run_pipeline.py       # orchestrator (idempotent — skip stage yang output-nya ada)
│   ├── 01_prepare_data.py    # --step inventory|split|noise|all
│   ├── 02_preprocess.py      # --step trim|b0|pack|all
│   ├── 03_train_lora.py      # [--merge-only] [--epochs N] [--skip-merge]
│   ├── 04_evaluate.py        # --mode b0|e1|e1-nonword|e2|e2-nonword|all [--model-path] [--out]
│   └── 05_generate_report.py # --step errors|report|all
├── data/                     # (gitignored — download via rsync, lihat §9)
│   ├── core-cleft/           # UPX mentah: wav+txt 29 speaker
│   ├── labels-cleft/         # 291 TextGrid SLT
│   ├── librispeech/          # test-clean (B0)
│   └── processed/            # wav trim silence (input semua eval/train)
├── models/
│   ├── lora_cleft/           # adapter terbaik (val 32.8% ep5) + train_config/log — IKUT di git
│   └── whisper-small.en-cleft-lora/  # merged 465MB (gitignored; regenerate: 03_train_lora.py --merge-only)
└── reports/                  # SEMUA bukti & hasil (ikut di git, FROZEN — jangan diubah)
    ├── summary/              # dokumen naratif: FINAL_REPORT.md, FINDINGS.md, M1_report.md, M4_error_analysis.md
    ├── metrics/              # hasil mentah: eval_*.json, error_analysis.json
    └── data_audit/           # audit trail data: split_manifest.json, quality_flags.json, inventory.csv, snr_audit.json, preprocess_log.json, b0_manifest.json
```

### reports/ — arsip bukti

**`reports/summary/`** (dokumen naratif)

| File | Isi |
|---|---|
| `FINAL_REPORT.md` | report ringkas hasil + limitations + related work |
| `FINDINGS.md` | log temuan F1–F9: semua angka, bukti, keputusan protokol, dan alasan (termasuk run 330% yang di-supersede) |
| `M1_report.md` | inventory dataset + alasan split |
| `M4_error_analysis.md` | 10 improvement terbesar, 7 regresi, pola substitusi E1/E2 |

**`reports/metrics/`** (hasil mentah per kondisi)

| File | Isi |
|---|---|
| `eval_b0_small.en.json` · `eval_e1_small.en.json` · `eval_e1-nonword_small.en.json` | hasil pretrained (B0/E1) termasuk hipotesis per utterance |
| `eval_e1_lora.json` · `eval_e1-nonword_lora.json` | hasil LoRA (E2) di test set identik |
| `error_analysis.json` | data per-utterance E1 vs E2 |

**`reports/data_audit/`** (audit trail data — dasar semua keputusan protokol)

| File | Isi |
|---|---|
| `split_manifest.json` | **split FROZEN v1.0** + sha256 — jangan diubah setelah eval |
| `quality_flags.json` | rule SNR<8dB + 15 utt yang di-flag |
| `inventory.csv` · `snr_audit.json` · `preprocess_log.json` · `b0_manifest.json` | inventory M1, audit SNR, log trimming, subset B0 |

---

## 8. Menjalankan

### Orchestrator (disarankan)

```bash
python scripts/run_pipeline.py                # semua stage, skip yang sudah ada output-nya
python scripts/run_pipeline.py --list         # status tiap stage
python scripts/run_pipeline.py --from train   # lanjut dari stage tertentu
python scripts/run_pipeline.py --only eval_e2
python scripts/run_pipeline.py --force        # rerun semua dari nol
```

Alur stage:

```
data ──► preprocess ──► eval_base ──► train ──► eval_e2 ──► report
(01)      (02)           (03 B0+E1)    (04 LoRA)  (05 E2)     (06)
```

### Manual per-stage

```bash
# 01 — data prep (setelah download data, lihat §9)
python scripts/01_prepare_data.py --step inventory   # statistik per speaker → reports/data_audit/inventory.csv
python scripts/01_prepare_data.py --step split       # split FROZEN → reports/data_audit/split_manifest.json
python scripts/01_prepare_data.py --step noise       # SNR audit → quality_flags.json

# 02 — preprocess
python scripts/02_preprocess.py --step trim          # → data/processed/cleft/
python scripts/02_preprocess.py --step b0            # subset LibriSpeech → data/processed/librispeech/
python scripts/02_preprocess.py --step pack          # (opsional) → cleft_data_and_model.zip (buat upload ke Drive)

# 03 — eval pretrained (B0 + E1 + E1-nonword)
python scripts/04_evaluate.py --mode b0
python scripts/04_evaluate.py --mode e1
python scripts/04_evaluate.py --mode e1-nonword

# 04 — LoRA training + merge (RTX 4050 6GB cukup; Colab T4 juga)
python scripts/03_train_lora.py --epochs 6           # train + auto-merge
python scripts/03_train_lora.py --merge-only         # merge adapter yang udah ada (tanpa train)

# 05 — eval E2 (test set IDENTIK)
python scripts/04_evaluate.py --mode e2
python scripts/04_evaluate.py --mode e2-nonword

# 06 — error analysis + report
python scripts/05_generate_report.py --step errors   # → M4_error_analysis.md
python scripts/05_generate_report.py --step report   # → FINAL_REPORT.md
```

Semua script menerima `--config configs/default.yaml` (default) — hyperparameter, path, dan constraint protokol ada di satu file itu.

### Colab (tanpa setup lokal, TANPA training ulang)

Cara tercepat: pakai **Drive pack** `cleft_data_and_model.zip` (~1.4GB) — isinya SEMUA yang dibutuhkan, extract langsung run:

| Isi pack | Path di zip | Buat apa |
|---|---|---|
| Data RAW UPX (wav+txt, 29 speaker) + labels SLT | `data/core-cleft/`, `data/labels-cleft/` | arsip mentah / rerun preprocess dari nol |
| Data PROCESSED (wav trimmed: train/val/test + B0 LibriSpeech) | `data/processed/` | input langsung eval & training |
| Adapter LoRA hasil training (+ train config/log) | `models/lora_cleft/` | merge ulang / audit hasil training |
| **Model FINAL merged** (small.en + LoRA, 465MB) | `models/whisper-small.en-cleft-lora/` | langsung dipakai eval E2, tanpa step merge |
| Manifests (split frozen, quality flags, b0) | `reports/data_audit/` | rujukan eval |

```bash
# 1. clone repo (dapat kode + reports + configs)
!git clone https://github.com/Gokongggggggg/whisper-lora-cleft.git /content/cleft
%cd /content/cleft
!pip install -q -r requirements.txt

# 2. mount Drive + extract pack (upload cleft_data_and_model.zip ke MyDrive/ dulu)
from google.colab import drive; drive.mount('/content/drive')
!unzip -q -o /content/drive/MyDrive/cleft_data_and_model.zip -d /content/cleft

# 3. LANGSUNG eval E2 — tidak perlu rsync, trim, merge, atau training apa pun
!python scripts/04_evaluate.py --mode e2
# hasil: reports/metrics/eval_e1_lora.json — harusnya WER 13.25% / CER 9.69%
```

Alternatif tanpa Drive pack (download data manual): rsync dari UltraSuite (~625MB, lihat §9) → `python scripts/02_preprocess.py --step trim` → `python scripts/03_train_lora.py --merge-only` → `python scripts/04_evaluate.py --mode e2`.

Training dari nol di Colab tetap bisa kalau mau (`python scripts/03_train_lora.py --epochs 6`, ~25–45 menit di T4), tapi tidak diperlukan untuk mereproduksi E2.

---

## 9. Download data (tidak ikut di git)

Butuh `rsync` (Windows: pakai WSL):

```bash
# UPX cleft: wav+txt saja (~625MB; file ultrasound .ult sengaja tidak diambil)
rsync -a --include='*/' --include='*.wav' --include='*.txt' --exclude='*' \
  ultrasuite-rsync.inf.ed.ac.uk::ultrasuite/core-cleft data/
rsync -a ultrasuite-rsync.inf.ed.ac.uk::ultrasuite/labels-cleft data/

# LibriSpeech test-clean (~330MB, baseline B0)
mkdir -p data/librispeech
curl -L -o data/librispeech/test-clean.tar.gz https://www.openslr.org/resources/12/test-clean.tar.gz
tar -xzf data/librispeech/test-clean.tar.gz -C data/librispeech
```

---

## 10. Environment

- Python 3.13 · `torch 2.7.1+cu118` (verified RTX 4050 Laptop 6GB) · `transformers 5.9.0` · `peft` · `jiwer` · `librosa` · `soundfile` · `datasets` · `noisereduce`
- Training LoRA di 6GB: batch 1 × grad-accum 16, fp16 + gradient checkpointing (~150–220 s/epoch, 6 epoch ≈ 16–20 menit)
- Inference: RTF 0.04–0.2 di GPU laptop → real-time capable (catatan: metric real-time penuh di luar scope track ini)
- Gotcha transformers 5.x (normalizer API berubah, model `*.en` menolak kwarg `language`, `condition_on_previous_text` ditolak generate, input fp32 harus di-cast fp16 saat training) — semua terdokumentasi di `reports/summary/FINDINGS.md` F8

---

## 11. Lisensi & sitasi

- **Data**: UltraSuite core-cleft © kontributor UltraSuite, **CC BY-NC 4.0** (non-commercial). Sitasi wajib:
  Eshky, A., Cleland, J., Ribeiro, M.S., Richmond, K., Renals, S. (2021). *Automatic audiovisual synchronisation for ultrasound tongue imaging.*
- **Baseline**: LibriSpeech test-clean (CC BY 4.0).
- **Model**: Whisper (MIT) · PEFT (Apache-2.0).
- Related work yang direferensikan di §6: arXiv 2609.03982, 2608.00186, 2502.08587, 2309.07927, 2209.10591, 2406.09873, 2505.20477, 2604.06507, 2406.06619.

---

*Semua angka di README ini dapat direproduksi dari `reports/metrics/*.json` (hasil mentah) dan pipeline di atas. Log temuan lengkap termasuk eksperimen yang gagal: `reports/summary/FINDINGS.md`.*
