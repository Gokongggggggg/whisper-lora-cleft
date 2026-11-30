# Execution Plan: Repository & Pipeline Refactoring (`whisper-lora-cleft-asr`)

## Objective
Refactor this repository into a clean, modular, reproducible ML engineering structure (`configs/`, `src/`, `scripts/`) while strictly preserving all frozen experimental artifacts, metrics, and backward compatibility with existing trained adapters.

---

## Strict Guardrails (DO NOT VIOLATE)
1. **Immutable Artifacts:** NEVER modify, delete, or overwrite anything inside `reports/` (especially `split_manifest.json`, `quality_flags.json`, `eval_*.json`, `FINAL_REPORT.md`, `FINDINGS.md`) or `models/lora_cleft/`.
2. **Logic Parity:** Do not alter model hyperparameters, text normalization rules (`normalization.py`), decoding constraints (`no_repeat_ngram_size=3`, `repetition_penalty=1.2`, `max_new_tokens=80`), SNR filtering thresholds (`SNR < 8 dB`), or random seeds (`seed=42`).
3. **Code Style:** Write clean Python code without inline comments. Use descriptive English variable names and explicit multi-line `for` loops instead of list comprehensions.

---

## Step-by-Step Execution Plan

### Phase 1: Safety Backup & Baseline Verification
1. Create a new git branch `refactor/clean-architecture` before touching any files.
2. Verify `.gitignore` excludes `data/`, `models/whisper-small.en-cleft-lora/`, `.qwen/`, `__pycache__/`, and `*.zip`, while keeping `models/lora_cleft/` and `reports/` tracked.
3. Record current SHA-256 hashes of `reports/split_manifest.json` and `reports/eval_e2_lora.json` (or equivalent E2 output) to verify zero regression after refactoring.

### Phase 2: Centralize Configuration & Dependencies
1. Create `configs/default.yaml` containing all paths, preprocessing settings (`snr_threshold: 8.0`, `seed: 42`), LoRA hyperparameters (`base_model: "openai/whisper-small.en"`, `r: 16`, `lora_alpha: 32`, `lora_dropout: 0.05`, `target_modules: ["q_proj", "v_proj"]`, `lr: 1e-4`, `epochs: 6`, `grad_accum: 16`), and generation constraints (`no_repeat_ngram_size: 3`, `repetition_penalty: 1.2`, `max_new_tokens: 80`).
2. Create `requirements.txt` pinning exact tested versions (`torch`, `transformers`, `peft`, `jiwer`, `librosa`, `soundfile`, `datasets`, `noisereduce`, `pyyaml`).

### Phase 3: Extract Core Logic into `src/`
Migrate reusable logic out of `pipeline/common/` and individual stage scripts into a proper Python package `src/cleft_asr/`:
1. `src/cleft_asr/__init__.py`
2. `src/cleft_asr/config.py`: YAML config loader and path resolver.
3. `src/cleft_asr/normalization.py`: Move `pipeline/common/normalization.py` here intact.
4. `src/cleft_asr/data.py`: Extract dataset inventory, speaker-disjoint split validation (`split_manifest.json` loader), and SNR audit filtering from `pipeline/01_data_prep/`.
5. `src/cleft_asr/preprocess.py`: Extract silence trimming and LibriSpeech B0 subset builder logic from `pipeline/02_preprocess/`.
6. `src/cleft_asr/modeling.py`: Extract Whisper loading, PEFT LoRA setup, training loop, and adapter merging logic from `pipeline/04_train/`.
7. `src/cleft_asr/evaluate.py`: Consolidate `pipeline/common/eval_whisper.py`, `pipeline/03_eval_pretrained/run_evals.py`, and `pipeline/05_eval_lora/run_evals.py` into a unified evaluator supporting modes `b0`, `e1`, `e1-nonword`, `e2`, and `e2-nonword`.
8. `src/cleft_asr/analysis.py`: Extract S/D/I breakdown, per-speaker WER aggregation, error analysis, and Markdown report generation from `pipeline/06_report/`.

### Phase 4: Build Clean CLI Entrypoints in `scripts/`
Replace the numbered folders inside `pipeline/` with thin, standardized CLI scripts using `argparse` that read `--config configs/default.yaml` and call `src/cleft_asr/`:
1. `scripts/01_prepare_data.py` (supports `--step inventory|split|noise|all`)
2. `scripts/02_preprocess.py` (supports `--step trim|b0|bundle|all`)
3. `scripts/03_train_lora.py`
4. `scripts/04_evaluate.py` (supports `--mode b0|e1|e1-nonword|e2|e2-nonword|all` and `--model-path`)
5. `scripts/05_generate_report.py`
6. Update `run_pipeline.py` (move to `scripts/run_pipeline.py`) so `--list`, `--from`, `--only`, and `--force` invoke the new `scripts/` entrypoints cleanly. Remove empty legacy folders (`pipeline/01_*` through `pipeline/06_*` and `pipeline/common/`) once all tests pass.

### Phase 5: Update Notebooks, Formatting & Documentation
1. Update imports and CLI commands inside `notebooks/colab_train_eval.ipynb` to match the new `src/` and `scripts/` paths.
2. Run `ruff check --fix .` and `ruff format .` across `src/` and `scripts/`.
3. Update `README.md` folder structure tree and CLI usage examples to reflect the new layout while keeping all experimental tables and citations intact.

---

## Verification Checklist (Agent Must Run Before Finishing)
- [ ] Run `python scripts/run_pipeline.py --list` to verify orchestrator stage detection.
- [ ] Re-run evaluation on the existing `models/lora_cleft/` adapter against a temporary output directory (`/tmp/verify_e2.json`) and confirm `WER == 13.25%` and `CER == 9.69%` match `reports/` identically.
- [ ] Verify `git status` shows zero unintended modifications to `reports/` and `models/lora_cleft/`.