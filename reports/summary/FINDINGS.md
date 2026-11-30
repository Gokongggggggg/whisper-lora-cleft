# FINDINGS LOG — Whisper LoRA Cleft Speech (model track)

> Living document. Ditulis incrementally biar aman dari context compaction. Semua angka = bukti dari script di `scripts/`, output mentah di `reports/`.
> Last updated: 2026-11-29 malam (sesi M1→M2)

## Status pipeline
- [x] M1: download, inventory, split frozen, noise audit
- [x] M2 prep: preprocess (trim silence), B0 subset builder, eval script, LoRA train script (Colab-ready), merge script, colab_bundle.zip (482MB)
- [x] M2: B0=3.89% / E1=49.25% / E1-nonword=303.88% (protocol v1.1)
- [x] M3: LoRA train LOKAL 6 epoch (best val 32.8% ep5) + E2=13.25% (79.4% gap tertutup)
- [x] M4: error analysis (100 improve/7 regresi) + FINAL_REPORT.md + limitations (closed prompt set, homophone spelling)
- [x] deep-research workflow: DONE (20 verified claims → F7)
- [ ] Handoff ke PRD app (di luar track ini)

## F5b — Preprocessing & B0 set (proof: reports/preprocess_log.json, b0_manifest.json)
- Silence trim (top_db=40, pad 100ms) applied to ALL audio identically: 225.0 → 224.8 min. Silence removal ~0% → wav UPX ternyata udah cukup tight; trim dipertahankan demi konsistensi pipeline, bukan karena dampak
- B0 clean baseline: LibriSpeech test-clean, 49 utts / **1079 words / 26 speakers** — word budget matched ke cleft test (1061 words), seed 42
- Env fix: transformers 5.9.0 pindahin EnglishTextNormalizer ke `transformers.models.whisper.tokenization_whisper`

## F1 — Dataset (proof: reports/inventory.csv, M1_report.md)
- UltraSuite core-cleft: 29 speaker (anak 3.4–10.8 th), 1441 wav+txt, 625MB (wav+txt only; ult dibuang)
- Prompt types: **A**=wordlists real-word (303 utt), **B**=nonwords 1 kata (576 utt, 18 unik: acha/afa/aka/ala/ama/ana...), **C**=sentences (470 utt, 14 unik), **E**=swallow task (92 utt) → **E di-exclude total, bukan ASR target** (temuan inventory; PRD awal ga nyebut)
- Primary (A+C): 773 utt / 5,229 kata / ~114 menit
- 0 wav corrupt/missing
- Audio: 22.05kHz mono 16-bit; banyak wav punya silence panjang (artifact dokumentasi UltraSuite FAQ)
- License **CC BY-NC 4.0** → non-commercial OK buat riset kampus; wajib cite Eshky et al. 2021
- Bonus: labels-cleft = 291 TextGrid transkripsi manual SLT, cover 21/29 speaker → aset error analysis M4
- Speaker sparse (train-only): 19F(4 utt), 26M(2), 32M(2), 34M(5), 05M(13)
- 01M & 14F punya sesi Therapy ekstra → eval pakai Assessment only; Therapy cuma buat train

## F2 — Split frozen v1.0 (proof: reports/split_manifest.json, sha256 44111b8164c45040...)
| Split | Speakers | Primary utt | Primary words | Nonword utt |
|---|---|---|---|---|
| train | 21 | 486 | 3325 | 400 |
| val | 09M,12F,14F | 95 | 638 | 67 |
| test | 01M,03F,11M,16M,30F | 154 | **1061** ✅ | 108 |
- Test cover 3 cleft type: BCLP(01M 10.4y), UCLP(03F 5.8y, 16M 9.3y), CP(11M 4.4y, 30F 7.4y)
- By speaker, bukan by utterance → ga ada speaker leakage
- **JANGAN diubah setelah eval mulai**

## F3 — Noise/SNR audit (proof: reports/snr_audit.json, quality_flags.json)
- Method: SNR est = p90(frame dB) − p10(frame dB), frame 23ms
- Global: median 24.9 dB (p5=14.8) → mayoritas bersih
- **03F (test!)**: median 13.7 dB — recording emang noisy; 5 utt terburuk semuanya nonword → ditahan di test (butuh coverage UCLP)
- **05M (train)**: median 9.4 dB — train-only, jadi noise augmentation alami
- Artifact mulai-sesi: 30F-001A (1.2dB), 14F-001A (0.8dB), 09M-025A (0.8dB)
- **Rule frozen**: SNR<8dB → exclude dari primary metric, lapor di sensitivity (WER all-utts). 15 utt keflag (6 test/5 val/4 train); dampak primary di test cuma 1 utt
- Keputusan: **no denoising** — preprocessing identik B0/E1/E2, yang di-trim cuma silence

## F4 — Keputusan locked
1. Base model: **whisper small.en** (Colab T4 buat train LoRA, infer lokal RTX 4050 6GB — torch 2.7.1+cu118 verified CUDA OK)
2. Nonword (B) = metric sekunder terpisah, ga dicampur primary WER (Whisper lexicon bias bakal "betulin" nonword → ngukur hal beda)
3. Normalizer: EnglishTextNormalizer (Whisper) + lowercase, sama semua kondisi; jiwer WER primary, CER secondary
4. RTF dicatat sebagai sanity check (bukan metric real-time penuh)

## F5 — Environment
- Python 3.13, torch 2.7.1+cu118 (CUDA True, RTX 4050 6GB), transformers 5.9.0, peft/jiwer/datasets/noisereduce installed
- WSL Ubuntu 24.04 dipake buat rsync download (rsync ga ada di Git Bash)
- Disk C: 52GB free sebelum download; dataset+b0 ~1GB total

## F6 — Hasil eval
### F6.3 — FINAL protocol v1.1 (whisper small.en, fp16, RTX 4050) — M2 SELESAI
Proof: reports/eval_{b0,e1,e1-nonword}_small.en.json

| Cond | WER primary | CER | S | D | I | RTF | n |
|---|---|---|---|---|---|---|---|
| **B0** LibriSpeech test-clean | **3.89%** | 2.17% | 25 | 12 | 5 | 0.203 | 49 utts/1079w/26 spk |
| **E1** cleft test primary | **49.25%** | 37.69% | 267 | 33 | 224 | 0.13 | 153 utts (1 SNR-flagged excluded) |
| E1 sensitivity (all utts) | 49.39% | — | — | — | — | — | 154 utts |
| **E1-nonword** (secondary) | 303.88% | 319.39% | 73 | 1 | 239 | 0.064 | 103 utts (5 flagged excluded) |

**G1 terjawab: gap B0→E1 = 45.4 poin absolut (12.7×).** Konsisten literatur (F7.1: whisper-small CLP 62.5%, child speech 18-40%).

Per-speaker E1 (variabilitas besar = severity proxy):
- 16M (UCLP 9.3y): 23.08% · 30F (CP 7.4y): 26.96% · 03F (UCLP 5.8y): 33.80% · 01M (BCLP 10.4y): 77.03% · 11M (CP 4.4y): 82.03%

**Insight penting — sumber insertion E1 BUKAN (semua) hallucination**: hyp memuat suara **terapis/penguji di rekaman klinis** ("good boy lets try that one again", "youre too quick... your turn", "good girl") + pengulangan anak. Whisper transcribe apa yang ada di audio. Implikasi: WER 49.25% sedikit overestimate gap "murni" artikulasi; protocol TETAP frozen (E2 denger audio identik → perbandingan fair), didokumentasikan sebagai limitation. Proof: 3 hyp terpanjang di eval_e1_small.en.json (11M-046C, 03F-034C, 30F-029A); median hyp words = median ref words = 7 → loop udah jinak.

Nonword 303.88% (I=239 >> S=73): konfirmasi prediksi lexicon bias — Whisper "mengoreksi" nonword (acha/afa/aka) ke kata nyata. WER nonword = ukuran lexicon bias, bukan akustik → tetap secondary, CER-nya lebih informatif.

_(run v1.0 lama: B0 2.38%, E1 330% karena repetition loop — lihat F6.1, udah di-supersede)_

### F6.1 — Run pertama (protocol v1.0, TANPA anti-hallucination): E1 jebol karena repetition loop
Proof: reports/eval_e1_small.en.json (run lama ditimpa; angka di bawah dari log task b3b8pjazi)
- B0 (LibriSpeech test-clean, 49 utts/1079w/26 spk): **WER 2.38%** (S=18 D=4 I=4) → sistem sehat di clean speech ✅
- E1 (cleft test, v1.0 decoding): **WER 330%** (S=257 D=72 **I=3283**) → BUKAN murni gap cleft; dominan **Whisper repetition-loop hallucination** di audio anak pelan/mumbling
  - Contoh bukti: 11M-Assessment-015A ref 1 kata → hyp "fine" ×446; 03F-Assessment-049C ref 7 kata → "funny sean is washing a dirty dish" loop ×46
  - Per-speaker: 01M 89%, 30F 262%, 16M 311%, 03F 457%, 11M 536%
- Kesimpulan: decoding default Whisper ga layak buat domain ini; WAJIB anti-hallucination params, identik semua kondisi

### F6.2 — Protocol v1.1 (frozen, berlaku semua kondisi B0/E1/E2)
1. **Anti-hallucination decoding**: `no_repeat_ngram_size=3, repetition_penalty=1.2, max_new_tokens=80` (catatan: `condition_on_previous_text` ditolak transformers 5.x → dibuang)
2. **Custom normalizer** (scripts/normalization.py): lowercase → strip punct → **per-digit expansion** ("1 2 3"≡"123"≡"one two three" → "one two three") → drop fillers (uh/um/hmm...) → collapse spaces
   - Alasan ganti dari EnglishTextNormalizer Whisper: normalizer Whisper collapse counted number words jadi digit concat ("one two three"→"123") → asimetrik vs hyp digit-string; A prompts = counting lists, ini kritis. Proof: test di log sesi (NORM_OK)
3. SNR<8dB rule tetap (quality_flags.json)

## F7 — Deep research (workflow wf_095f275b-fff, 102 agents, 20 verified claims)
Synthesis manual (agent synthesizer gagal — socket closed). Full output: .qwen/sessions/.../workflows/runs/wf_095f275b-fff/output.json

### F7.1 — Ekspektasi angka buat eksperimen kita
- **Whisper-small pretrained di CLP speech: pooled WER 62.46%, PER 52.72%** (arxiv 2609.03982, vote 2-1) → pembanding langsung buat E1 kita; kalau E1 v1.1 kita di kisaran 40-90%, masuk akal literatur
- Fine-tuning severity-aware nurunin 62.46% → **22.72%** (~40 poin absolute) di data klinis kecil (2609.03982, 3-0) → E2 punya preseden gain besar, tapi itu full/severity-aware FT, bukan LoRA polos
- Fine-tuned Whisper di NMCPC: WER 4.4% normal / 5.5% mild / 16.1% moderate / **52.1% severe** (2608.00186, 3-0) → severity itu variabel dominan; UPX ga punya label severity, tapi slt_labels TextGrid bisa proxy buat error analysis
- Children speech umum: zero-shot Whisper 18-26% WER di MyST/CSLU Kids (2502.08587, 3-0); adult LibriSpeech <2% → gap anak-vs-dewasa ~1 order, konsisten B0 kita 2.38%
- MyST fine-tune Whisper-Small: 13.93% → 9.11% (~35% relative) (2309.07927, 3-0) → magnitude realistis adaptasi child speech

### F7.2 — LoRA vs full FT & risiko
- Data ~80 menit/30 speaker **jauh di bawah** skala yang prior work anggap layak buat full FT (mereka nolak 2.2 jam/60 speaker sebagai "too small", 2502.08587, 3-0) → pilihan LoRA kita tepat secara literatur
- LoRA-Whisper multilingual: +18.5% relative WER gain (2406.06619, 2-1); Perceiver-Prompt (Interspeech 2024) pake LoRA sebagai stage-1 adaptasi dysarthric speech (2406.09873, 3-0) → LoRA viable buat clinical speech
- **Caution**: di gap adaptasi SANGAT besar (zero-resource language), full FT ngalahin LoRA r=64 sampai 33 pp (2604.06507, 3-0) → kalau E2 kita gain-nya kecil, LoRA capacity bisa jadi salah satu penjelasan; bahasa kita English (covered Whisper) jadi gap-nya domain bukan language — risiko lebih kecil
- Conventional single-stage FT generalizes poorly di kondisi CLP low-resource heterogeneous (2608.00186, 3-0); model merging multi-run ngasih 12-16% relative WER decrease & efektif di low-data (2505.20477, 3-0/2-1) → kalau ada waktu lebih, multi-seed LoRA + merging = upgrade path murah

### F7.3 — Metodologi eval
- **WER aja miskin sinyal di error rate tinggi** khas disordered speech (2209.10591, 3-0); BERTScore lebih correlate sama penilaian SLP & robust ke orthographic errors (2209.10591, 3-0) → pertimbangkan metric pelengkap semantic di M4; minimal CER + S/D/I breakdown (udah di protokol kita)
- Normalization rigor disebut eksplisit sebagai faktor (contraction/normalization errors ngerusak WER padahal meaning preserved) → custom normalizer v1.1 kita sejalan; dokumentasikan di report
- Nonword/SNR/speaker-disjoint: ga nemu klaim terverifikasi spesifik → protokol kita (SNR<8dB exclude, speaker-disjoint split, nonword secondary) = keputusan defensible, tulis sebagai design choice + limitation
- **Prior work pake UltraSuite/UPX cleft corpus buat ASR: TIDAK ketemu** di 20 claims → novelty angle buat report kita (first Whisper+LoRA eval di UPX cleft sejauh yang terverifikasi); tetap cek manual sitasi 2609.03982/2608.00186 (mereka pake corpus India/NMCPC, bukan UPX)

### F7.4 — Implikasi keputusan (update PRD)
1. Framing ekspektasi E1: ~40-90% WER wajar; JANGAN kaget kalau E2 masih >30% — severe CLP tetep 52% setelah FT (2608.00186)
2. Success criteria "delta jujur" makin relevan: literatur nunjukin gain 10-40 poin mungkin, tapi di 80 menit data LoRA r=16 realistisnya modest
3. M4 error analysis: pakai slt_labels TextGrid (21/29 speaker) buat severity proxy + bandingkan pola S/D/I vs literatur
4. Sitasi wajib di report: 2609.03982, 2608.00186, 2502.08587, 2309.07927, 2209.10591, 2406.09873, 2505.20477, 2604.06507, 2406.06619 + Eshky et al. 2021 (dataset)

## F8 — M3 LoRA training (LOKAL di RTX 4050 6GB, bukan Colab — ternyata muat)
Config: whisper small.en + LoRA r=16 alpha=32 dropout=0.05 target q_proj,v_proj (encoder+decoder); trainable **1,769,472 params (0.73%)**; batch 1 × grad-accum 16 (eff. 16); AdamW lr 1e-4 linear schedule warmup 20; fp16 + gradient checkpointing; data = 483 primary utts train (SNR-flagged excluded), val 93 utts; early stop kalau val WER ga improve 2 epoch; seed 42.
- Smoke test 1 epoch: loss 3.19, val WER 86.78%, 406s/epoch, VRAM aman (proof: log task bdorzx4gy, models/lora_smoke)
- Full run 6 epochs: task bb9ukz5vi, output models/lora_cleft/adapter_best + train_log.json
- **Hasil training**: val WER 83.12 → 51.75 → 48.25 → 35.99 → **32.80 (best, epoch 5)** → 35.99 (epoch 6, naik → best checkpoint epoch 5 kepake). Train loss 3.17 → 0.13 (indikasi mulai overfit di epoch 6, early-stop nangkep). ~150-220s/epoch lokal.
- Fixes sepanjang jalan: transformers 5.x normalizer API (→ custom), language kwarg ditolak english-only model, condition_on_previous_text ditolak, input_features fp32 vs model fp16 (→ cast di train loop)
- E2 plan: merge_adapter.py → models/whisper-small.en-cleft-lora → eval_whisper.py --condition e1 --model <merged> --tag lora (GEN_KWARGS + normalizer identik E1)

## F9 — HASIL FINAL E2 (M3 selesai) — proof: reports/eval_e1_lora.json, eval_e1-nonword_lora.json, error_analysis.json, FINAL_REPORT.md

| Cond | WER primary | CER | S | D | I | RTF |
|---|---|---|---|---|---|---|
| B0 clean | 3.89% | 2.17% | 25 | 12 | 5 | 0.203 |
| E1 cleft pretrained | 49.25% | 37.69% | 267 | 33 | 224 | 0.13 |
| **E2 cleft LoRA** | **13.25%** | **9.69%** | 103 | 29 | 9 | 0.039 |

- **G2 terjawab: delta E1→E2 = −36.0 poin absolut (−73% relative). LoRA menutup 79.4% gap B0→E1.**
- Per-speaker E1→E2: 01M 77.0→40.1 · 03F 33.8→11.7 · 11M 82.0→12.0 · 16M 23.1→0.5 · 30F 27.0→0.0
- Utterance-level: **100 improve / 7 regresi / 47 unchanged** (mayoritas unchanged udah 0%)
- Insertion collapse 224→9: LoRA juga mengurangi transkripsi suara terapis/loop — model belajar boundary prompt
- **Nonword (TIDAK pernah dilatih)**: WER 303.9→207.8, **CER 319.4→145.1**, I 239→116 → adaptasi akustik general ke materi tak dilihat = bukti bukan murni hafalan prompt
- E2 sensitivity (all utts): 13.5% · RTF 0.039 (lebih cepat dari E1 — generasi lebih pendek, ga ngelantur)
- Error pattern E1 top: a→i (x23), **shaun→sean, stewarts→stuarts** (homophone spelling — prompt orthography meng-inflate WER; limitation), one→ten, chap→chat
- Error pattern E2 residual: tore→core, saw→still, sam→stand — sisa substitusi konsonan khas cleft (real articulation errors)
- **Caveat jujur (wajib di report)**: prompt set tertutup (46 A + 14 C unik, diulang lintas speaker) → LoRA bisa "mengenali prompt" lintas speaker; ini generalisasi within-corpus, bukan open-vocabulary ASR. Mitigasi bukti: nonword gain (materi tak dilihat) + speaker-disjoint split
- 7 regresi: cek detail di reports/M4_error_analysis.md
