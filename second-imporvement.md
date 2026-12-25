# Second Improvement: Training Pipeline Rigor, Database v2 Integration & Deterministic Evaluation

This document details all code quality, methodological, security, and reproducibility upgrades made to [`advanced_medical_lora_server_disease_based.ipynb`](advanced_medical_lora_server_disease_based.ipynb) so that training and evaluation results are suitable for academic paper submission.

---

## 1. Summary of Changes in `advanced_medical_lora_server_disease_based.ipynb`

### 1.1 Zero-Leakage Database v2 Integration & Strict Held-Out Testing (Cells 5, 6, 8, 9)
- **Previous Issue:** The notebook previously loaded raw `multi_intent_disease_queries(method3).json` (which had 66.14% duplicate queries) and performed a 2-way `train_test_split`, then passed `dataset["test"]` directly to `SFTTrainer(eval_dataset=...)` with `load_best_model_at_end=True`. This caused **78.8% train/test leakage** and used the test split for checkpoint selection.
- **Fix Applied:**
  - Replaced `prepare_training_data_enhanced` with `prepare_training_data_v2` loading the pre-stratified, zero-leakage splits from `./database/v2/splits/`:
    - `method3_train.json` (**754** samples) -> `dataset["train"]`
    - `method3_val.json` (**162** samples) -> `dataset["validation"]` (passed to `SFTTrainer(eval_dataset=...)`)
    - `method3_test.json` (**161** samples) -> `dataset["test"]` (**strictly held out** until final evaluation)

### 1.2 Prompt-to-Target Format Alignment & Canonical Alias Parsing (Cells 5, 6, 7)
- **Previous Issue:** `SYSTEM_PROMPT` requested `[افسردگی اساسی,کم‌خونی,...]` (always 3 items, unquoted), while the training target used Python `f"{diseases}"` (single-quoted Python `repr`). Evaluation parsing had no Persian normalization (`ی`/`ک`, ZWNJ) or alias canonicalization.
- **Fix Applied:**
  - Aligned `SYSTEM_PROMPT` and training targets to a single deterministic **valid JSON array** format (`json.dumps(diseases, ensure_ascii=False)`) supporting variable **1–4** probable diseases.
  - Upgraded `parse_disease_list` with strict JSON parsing first (plus regex fallback), Arabic/Persian character normalization (`normalize_persian_label`), and canonical alias lookup via `./database/v2/canonical_alias_map.json`. Added `return_parse_status=True` to track JSON compliance rate.

### 1.3 Training Schedule & Ablation Configurability (Cells 5, 7, 9)
- **Previous Issue:** `warmup_steps=100` was larger than an entire 1-epoch training run (~47 steps with 754 samples and effective batch size 16), meaning the learning rate never finished warming up.
- **Fix Applied:**
  - Replaced `warmup_steps=100` with **`warmup_ratio=0.08`**.
  - Set `num_train_epochs=Config.NUM_EPOCHS` (default **3** epochs), `eval_steps=15`, `save_steps=30`, `logging_steps=5`.
  - Surfaced clean top-level ablation constants (`LORA_R`, `LORA_ALPHA`, `USE_DORA`, `NEFTUNE_ALPHA`, `NUM_EPOCHS`, `LORA_TARGET_MODE` supporting `"all_linear"` vs. `"attention_only"`) and dynamic `EXPERIMENT_NAME` naming.

### 1.4 Dynamic LaTeX Tables & Training Metrics (Cell 10)
- **Previous Issue:** `save_and_plot_training_metrics` hardcoded `LoRA Rank ($r$) & 32` and `Optimizer & 8-bit Paged AdamW` in the generated `.tex` table, causing inaccurate tables during ablation runs.
- **Fix Applied:** Updated `summary_stats` and `latex_table` to read `lora_config.r`, `lora_config.lora_alpha`, `use_dora`, `neftune_noise_alpha`, `num_train_epochs`, `warmup_ratio`, and `trainer.args.optim` dynamically.

### 1.5 Deterministic Full-Test Evaluation & Zero-Shot Baseline (Cells 21, 25)
- **Previous Issue:** `evaluate_disease_model` defaulted to `num_samples=5` in the cell call and used stochastic sampling (`do_sample=True, temperature=0.1`), producing non-deterministic paper numbers.
- **Fix Applied:**
  - Changed default evaluation to `num_samples=None` (evaluates **all 161** held-out test samples).
  - Switched both `test_single_generation` and `evaluate_disease_model` to **greedy decoding (`do_sample=False`)** for 100% reproducible metrics.
  - Added **Exact Match (EM)** and **JSON Format Validity (%)** alongside Hit@1, Precision, Recall, F1, Jaccard, ROUGE-1, ROUGE-2, and ROUGE-L, and exported `{experiment_name}_eval_summary.json` and `{experiment_name}_eval_latex_table.tex`.
  - Added `evaluate_zero_shot_baseline(tokenizer, dataset)` to benchmark the un-finetuned `Qwen/Qwen2.5-7B-Instruct` base model on the exact same held-out test set.

### 1.6 Security & Colab/Local Portability (Cells 1, 2, 14, 15, 26)
- **Security:** Removed the hardcoded Weights & Biases API key from Cell 2; replaced with `WANDB_API_KEY` environment variable / Colab `userdata` lookup and safe fallback (`report_to="none"`).
- **Portability:** Guarded Colab-specific cells (`!git clone`, `google.colab.drive`, `/content/...` Drive backups) with `if "google.colab" in sys.modules:` so the same notebook runs seamlessly in both Google Colab and local Jupyter environments.

---

## 2. Verification
- Verified Python AST syntax across all **27** cells of `advanced_medical_lora_server_disease_based.ipynb` with zero warnings or syntax errors.
- Verified `parse_disease_list` on **161 / 161 (100%)** samples in `database/v2/splits/method3_test.json`.

---

## 3. Repository Cleanup: Removed Excessive & Redundant Files (Separate Commit)
Removed stale runtime artifacts, scratch dumps, and exact duplicate files from git tracking and added output folders to `.gitignore`:
- `wandb/` (6 local W&B binary run cache files)
- `medical_lora_output/` (3 empty TensorBoard `.tfevents.` files from `Oct09`)
- `scripts/refactored_medical_lora.ipynb` (exact duplicate of root `refactored_medical_lora.ipynb`)
- `scripts/inference/nlu-lora-inference (1) - Copy.ipynb` (redundant `- Copy` notebook duplicate)
- `logs/output_text2.txt` and `logs/output_text3.txt` (tiny 84–90 byte scratch stdout snippets)
- Updated `.gitignore` to exclude `wandb/`, `medical_lora_output/`, `results_*/`, and `final_model_*/`.

