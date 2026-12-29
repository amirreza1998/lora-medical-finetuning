# Third Improvement: Journal Evaluation Suite, GPU/DoRA Runtime Fixes & Fast Inference

This document summarizes every change, bug fix, performance optimization, and verified experimental result added between [`second-imporvement.md`](second-imporvement.md) (`24dc7b8`) and the current commit.

---

## 1. Chronological Changes Since `second-imporvement.md`

### 1.1 Journal-Grade Ablation Presets, Figures & Statistical Rigor (`9f3cb0f`)
- **Added [`scripts/data_pipeline/generate_dataset_paper_figures.py`](scripts/data_pipeline/generate_dataset_paper_figures.py):** Generates 300 DPI `paper_artifacts/figures/fig1_dataset_v2_overview.pdf/.png` (4 panels: clinical specialty coverage across splits, v1 vs. v2 data quality/leakage audit, variable cardinality 1–4 vs. fixed 3, provenance breakdown) and `paper_artifacts/tables/table2_specialty_distribution.tex` using English academic labels for crisp rendering.
- **Updated [`requirements_colab.txt`](requirements_colab.txt):** Added `numpy`, `scipy`, `evaluate`, `rouge_score`, `matplotlib`, `seaborn`, and `tqdm`.
- **Added [`PAPER_AND_COLAB_GUIDE.md`](PAPER_AND_COLAB_GUIDE.md):** End-to-end Colab Pro GPU, preset, and artifact export guide.
- **Upgraded [`advanced_medical_lora_server_disease_based.ipynb`](advanced_medical_lora_server_disease_based.ipynb):**
  - Added `EXPERIMENT_PRESETS` (`zero_shot_base`, `lora_r16_attn`, `lora_r32_all`, `dora_r32_all`, `dora_r32_neftune5`, `dora_r32_neftune5_kb_aug`, `qwen14b_dora_r32_neftune5`), `set_seed(42)`, `MAX_LENGTH=512`, `EarlyStoppingCallback`, `use_rslora` support, and optional train-only KB long-tail augmentation (`build_kb_long_tail_augmentation`).
  - Added **95% Bootstrap Confidence Intervals (`n=1000`)**, **Micro-F1 / Macro-F1**, **Clinical Error Taxonomy**, **Top-12 Per-Specialty F1**, **Cardinality Calibration Heatmap**, **Provenance Breakdown**, **latency (`ms/query`)**, **paired bootstrap significance $p$-values**, `master_ablation_table.tex`, qualitative LaTeX cases, and automatic `paper_artifacts_bundle.zip` packaging.

### 1.2 Training Runtime Fixes for Colab (`8bf2195`)
- **Problem:** Training crashed with `UserWarning: None of the inputs have requires_grad=True` and `RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn` under frozen base embeddings + QLoRA/DoRA + default reentrant gradient checkpointing. Additionally, T4 (`14.6 GB`, `sm_75`) emulated `bf16=True` instead of native `fp16`.
- **Fixes:**
  - Set `gradient_checkpointing_kwargs={"use_reentrant": False}` in both `prepare_model_for_kbit_training(...)` and `TrainingArguments(...)`, set `model.config.use_cache = False`, and explicitly called `enable_input_require_grads()` on the wrapped `PeftModel`.
  - Added `supports_native_bf16()` checking `torch.cuda.get_device_capability(0)[0] >= 8` (Ampere+ L4/A100 use `bf16`; T4 uses `fp16`).
  - Added `_preflight_backward_check(trainer)` printing exact library versions and verifying `valid_label_tokens > 0`, `loss.requires_grad == True`, and finite initial loss before training.
  - Switched W&B login to `os.environ["WANDB_API_KEY"]` + `wandb.login()`.

### 1.3 Persian-Aware ROUGE & LaTeX Cleanup (`2ef38c1`)
- **Problem:** HuggingFace `rouge_score` uses an ASCII-only tokenizer that strips all Persian characters, causing `ROUGE-1/2/L = 0.0%`. LaTeX outputs printed Python enum names (`OptimizerNames.PAGED_ADAMW_8BIT`, `SchedulerType.COSINE`) and double-escaped underscores (`\\\\_`).
- **Fixes:**
  - Replaced `evaluate.load("rouge")` with dependency-free Unicode/Persian **`compute_persian_rouge()`** (using `normalize_persian_label`, Persian/Arabic token regex, n-gram F1, and LCS-based ROUGE-L). On the uploaded `zero_shot_base` CSV, ROUGE corrected from **`0.0 / 0.0 / 0.0`** to **`3.11% / 0.76% / 2.98%`**.
  - Added `_clean_enum_str()` for clean `paged_adamw_8bit` / `cosine` output and fixed LaTeX `\_` escaping.
  - Switched the standalone checkpoint reloader from hardcoded `torch.bfloat16` to `torch.float16` (now auto-detected via compute capability in the latest commit).

### 1.4 Colab Notebook Reorganization (`fb1f791`, by user)
- Added Drive mount (**Cell 0**) and GPU cleanup cell (**Cell 1**), shifting cell indices to 0–28.

### 1.5 Inference Speedup — Fixing `132.85 s/it` Evaluation (`fa4e320`)
- **Problem:** Evaluating `dora_r32_neftune5` crawled at **`132.85 s/it` (~5.7 hours)** because `use_cache` was still `False` from training, gradient checkpointing remained enabled, generation ran at `batch_size=1`, and Qwen2.5 emitted `temperature`/`top_p`/`top_k` warnings with `do_sample=False`.
- **Fixes (Cells 23 & 27):**
  - Enabled `use_cache=True`, called `gradient_checkpointing_disable()`, and wrapped generation in `torch.inference_mode()` (restoring prior flags in `finally:`).
  - Added **batched greedy generation** (`padding_side="left"`), `<|im_end|>` early stopping with `max_new_tokens=80`, and a deep-copied `generation_config` clearing `temperature`/`top_p`/`top_k`.

### 1.6 GPU OOM Prevention, Hidden-Ref Cleanup & DoRA Caching (Current Commit)
- **Root Causes Diagnosed from Colab Traceback (`14.06 / 14.56 GB` OOM inside `peft/tuners/lora/dora.py:97`):**
  1. Running **Cells 10–11** (*load base model + `SFTTrainer`*) and then **Cell 21** (*Force GPU Execution*) left `trainer.model` alive because Cell 21 only deleted `['model', 'base_model', 'model_peft']` — loading **two full 4-bit copies of Qwen2.5-7B-Instruct** on the T4.
  2. `globals().pop(...)` alone did not free VRAM when `sys.last_traceback` (OOM frame stack) or IPython's `_` / `Out` cache still held strong references to the model/trainer.
  3. In `peft 0.22.0`, `get_lora_weight()` allocated a **`1.34 GiB` `torch.eye(18944, 18944)`** matrix (FSDP workaround) inside `down_proj`, and setting `ENABLE_DORA_CACHING = True` then cached full dense `(out, in)` matrices across all 196 DoRA layers on GPU (pushing VRAM from **`5.94 GB` → `13.15 GB`** on a `14.56 GB` T4 and causing an OOM).
- **Fixes Applied in [`advanced_medical_lora_server_disease_based.ipynb`](advanced_medical_lora_server_disease_based.ipynb):**
  - **Cell 1:** Added `import gc, sys, torch` (prevents `NameError` on fresh kernels), clears `trainer`/`trained_model`/`model`/`base_model`/`model_peft`/`eval_model`, clears `sys.last_traceback`/`last_value`/`last_type` and IPython `_`/`Out` cache, runs double `gc.collect()` + `torch.cuda.empty_cache()` + `torch.cuda.ipc_collect()`, and warns to restart the runtime if VRAM remains `> 1 GB`.
  - **Cell 21 (Standalone Eval-Only Loader):** Performs the same thorough cleanup before loading, uses compute-capability dtype (`bf16` on L4/A100, `fp16` on T4), **automatically loads `dataset` via `prepare_training_data_v2` if Cell 10 was skipped**, removes the stale `lora_r32_neftune_on` fallback path, enables `use_cache=True` + `gradient_checkpointing_disable()`, keeps **`ENABLE_DORA_CACHING = False`**, and monkey-patches `DoraLinearLayer.get_lora_weight` to compute **`lora_B.weight @ lora_A.weight`** directly (eliminating the `1.34 GiB` `torch.eye` and cache explosion).
  - **Cells 23 & 27:** Apply the same low-VRAM single-GPU DoRA matmul patch with `ENABLE_DORA_CACHING = False`. Cell 27 selects **`eval_batch_size=4`** on T4 (`<20 GB`) and **`8`** on L4/A100 (`>=20 GB`).

---

## 2. Verified Experimental Results So Far

- **`zero_shot_base` (Complete, `n=161` held-out test, greedy decoding):**
  - JSON Format Validity: **96.89%** (156/161)
  - Hit@1: **1.86%** `[0.0, 4.35]` | Precision: **1.14%** | Recall: **1.24%**
  - Sample-F1: **1.17%** `[0.35, 2.22]` | Micro-F1: **1.22%** | Macro-F1: **0.75%**
  - Jaccard: **0.69%** | Exact Match: **0.0%** `[0.0, 0.0]`
  - Out-of-KB Hallucination Rate: **86.06%** (139/161 queries)
  - Persian Unicode ROUGE-1 / ROUGE-2 / ROUGE-L *(recomputed)*: **3.11% / 0.76% / 2.98%**
- **`dora_r32_neftune5` (Training Complete; Cell 27 Test Evaluation Pending):**
  - Trainable Parameters: **82,130,944 / 4,435,103,232 (1.8518%)** | Adapter Size: **328.53 MB**
  - Final Train Loss / PPL: **0.0514 / 1.0527** (step 140)
  - Best Validation Loss / PPL: **0.1542 / 1.1667** (step 135)
  - Peak VRAM: **13.48 GB** | Wall Time: **155.22 min** (NVIDIA T4, `fp16`)

---

## 3. Exact Cell Execution Order (Cells 0–28)

### A. Training a New Experiment
*(Run Cell 0 and Cell 3 once per session. Use **Runtime → Restart session** before a new run if VRAM stays >1 GB after Cell 1.)*
1. **Cell 0** — Mount Google Drive
2. **Cell 1** — Free GPU memory *(safe on fresh kernels)*
3. **Cell 3** — Clone/cd repo, install `requirements_colab.txt`, generate `fig1_dataset_v2_overview` & `table2`
4. **Cell 4** — W&B login *(reads `WANDB_API_KEY` secret; falls back offline)*
5. **Cell 6** — Imports
6. **Cell 7** — Set `ACTIVE_PRESET` & define `load_base_model()`
7. **Cell 8** — `prepare_training_data_v2` & optional KB augmentation
8. **Cell 9** — Normalization, alias parser, `create_optimized_lora_config`
9. **Cell 10** — Load base model + Database v2 splits + LoRA config
10. **Cell 11** — Initialize `SFTTrainer` (non-reentrant GC, adaptive batch size)
11. **Cell 12** — Define `save_and_plot_training_metrics`
12. **Cell 13** — Run preflight check + train + save adapter & 4-panel loss plot
13. **Cell 17** — Back up repo/checkpoints to Google Drive
14. *(Optional immediately after training)* **Skip Cell 21!** Go straight to **Cell 23** (single check) → **Cell 27** (full evaluation + `paper_artifacts_bundle.zip`) → **Cell 28** (final Drive backup).

### B. Testing / Evaluation Only (Already-Trained Checkpoint — No Re-Training!)
*(Always do **Runtime → Restart session** first if you previously hit an OOM!)*
1. **Cell 0** — Mount Google Drive *(copy your saved `final_model_<NAME>` and previous `paper_artifacts/runs` from Drive into `/content/lora-medical-finetuning/` if this is a fresh VM)*
2. **Cell 3** — Clone/cd repo & install dependencies
3. **Cell 6** — Imports
4. **Cell 7** — Set `ACTIVE_PRESET` to the checkpoint name (e.g., `"dora_r32_neftune5"`)
5. **Cell 8** — Define `prepare_training_data_v2`
6. **Cell 9** — Define `parse_disease_list` & `SPECIALTY_EN_MAP`
7. **STOP & SKIP Cells 10, 11, 12, 13, 14!** *(Do NOT run them — Cell 21 loads both the dataset and the checkpoint!)*
8. **Cell 21** — Clean GPU + auto-load dataset + load base model + adapter + apply low-VRAM fast DoRA matmul patch
9. **Cell 23** — Quick single-sample sanity check (`test_single_generation`)
10. **Cell 27** — Full deterministic batched evaluation (`n=161`) + `fig_eval_*` + `master_ablation_table.tex` + `paper_artifacts_bundle.zip`
11. **Cell 28** — Final backup to Google Drive
