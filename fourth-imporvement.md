# Fourth Improvement: DSM-5 Psychology v3, Pilot Audit Fixes, Dataset Expansion & Kaggle Notebook

This document summarizes every change, bug fix, experimental audit, dataset expansion, and new platform notebook added since [`third-imporvement.md`](third-imporvement.md) (`d2f22f9`, tagged `v2.0-medical-dora` on `main`).

---

## 1. Branch Separation & Baseline Protection
- **Somatic Medical v2 (`main`):** Tagged at **`v2.0-medical-dora`** (`d2f22f9`: `n=161` held-out test, Hit@1 `75.78%`, Sample-F1 `66.67%`, OOV `2.25%`).
- **PR #1 cleanup (`9640f25`):** Reverted accidental merge PR #1 cleanly with `git revert --no-edit -m 1 b50b511` on `main` (verified `git diff --stat v2.0-medical-dora..main` is empty — zero force-push, zero lost work).
- **Psychology v3 (`feat/psychology-v3-dsm5`):** All DSM-5 psychology code, datasets, pilot fixes, expanded data, and the new Kaggle notebook live exclusively on this branch.

---

## 2. DSM-5 Psychology v3 Architecture (`640db10`)
Added [`scripts/psychology_v3/`](scripts/psychology_v3/) and [`database/v3_psychology/`](database/v3_psychology/):
- **`build_psychology_kb_v3.py` → `disorder_knowledge_base_v3.json`:** **32 canonical DSM-5 / ICD-10-CM entries** (`PSY_001`–`PSY_032`) with `core_symptoms`, `duration_criteria`, `severity_indicators`, `common_comorbidities`, `differential_exclusions`, acute crisis class (`بحران حاد خودکشی / آسیب به خود`), and **3 sub-clinical negative controls** (`استرس موقعیتی طبیعی`, `سوگ طبیعی`, `اضطراب امتحان خفیف`).
- **`canonical_alias_map_v3.json`:** **139** disorder alias lookup keys + **22** colloquial-to-clinical Persian symptom mappings.
- **`external_datasets_registry.json`:** Curated references for *Zhixin (2026)*, *MHINDR (2025)*, *DAIC-WOZ / E-DAIC*, *Reddit Mental Health*, *Farsi Mental State (2025)*, and *Multilingual Mental Health NLP Collection*.
- **`dsm5_utils.py`:** Reusable lexical DSM-5 RAG retriever (*Zhixin*-style), optional external CSV/JSON loader, structured JSON parser (`primary_hypothesis`, `differential_disorders`, `missing_info`, `risk_flag`), and psychology screening evaluator (`primary_accuracy_pct`, `topk_differential_hit_pct`, `crisis_recall_pct`, `subclinical_specificity_pct`).
- **Notebook Feature Toggles (`USE_PSYCHOLOGY_V3`, `ENABLE_DSM5_STRUCTURED_OUTPUT`, `ENABLE_DSM5_RAG`, `INCLUDE_SUBCLINICAL_NEGATIVES`, `INCLUDE_CRISIS_INTENT`, `INCLUDE_METHOD2_INTENTS`, `USE_EXTERNAL_DATASETS`, `EXTERNAL_DATASET_FILES`):** Toggleable directly in the config cell.

---

## 3. Runtime, Evaluation & Audit Fixes (`c69840d` → `31c1daa`)
| Commit | Fix | Why It Was Needed |
| :--- | :--- | :--- |
| `c69840d` | Explicit `-b feat/psychology-v3-dsm5` clone & checkout in Cell 5 | Plain `git clone` pulled `main` instead of the psychology branch. |
| `cdeda30` | `per_device_eval_batch_size=1`, `per_device_train_batch_size=1` (`grad_accum=16`), `eval_accumulation_steps=1`, `prediction_loss_only=True`, dynamic `epoch` eval for `<250` train rows, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before `import torch` | Default `eval_batch_size=8` with Qwen2.5 `152k` vocab at `MAX_LENGTH=768` allocated **`3.11 GiB`** in `cross_entropy()` during validation and OOM'd on T4 (`14.56 GB`). |
| `bf06c5d` | Support `Config.IS_ZERO_SHOT` directly in Cell 23 + set `reference_run="psych_v3_dora_r32_neftune5"` in Cell 29 | `zero_shot_base` has no saved LoRA adapter folder (`FileNotFoundError`), and paired bootstrap tests referenced the somatic model name. |
| `31c1daa` | Safe `try/except` `trl` import guard (Cells 5, 8, 13); `"disorders"` support in `build_kb_long_tail_augmentation()`; `max_new_tokens=320` for structured DSM-5 JSON (Cells 25, 29); `gt_risk_flag`/`pred_risk_flag` CSV logging; `"N/A"` for zero-support DSM-5 metrics (`dsm5_utils.py`); dynamic `master_ablation_table.tex` caption & `n` | Fixed Colab `trl.trainer.utils.generate_model_card` mismatch, silent KB augmentation no-op on v3, mid-JSON truncation (`7/18` parse failures on `lora_r16_attn`), misleading `0.0%` zero-support metrics, and hardcoded `Database v2 (n=161)` caption. |
| *(this commit)* | Count `primary_hypothesis` with `min_count=max(min_count, 8)` inside `build_kb_long_tail_augmentation()` for psychology KB | On the expanded `218`-row train split, total mentions (`primary + differential`) exceeded `5` for every disorder, returning `0` aug rows. Counting `primary_hypothesis` with `min_count=8` cleanly adds **`+35`** train-only DSM-5 grounding examples. |

---

## 4. Audited Pilot Benchmark (`121`-row Seed, `n = 18` Held-Out Test)
Before expanding the dataset, all 4 core presets completed end-to-end on Colab T4 (`bf06c5d` / `31c1daa`):

| Experiment | Trainable | Hit@1 | Sample-F1 (95% CI) | Micro-F1 | Macro-F1 | EM | OOV | Latency | Sig. vs Ref |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `psych_v3_dora_r32_neftune5_kb_aug`\* | 1.85% | **44.4%** | **30.2%** `[18.1, 42.6]` | 29.2% | **13.4%** | **5.6%** | 4.55% | 52.3 s | `p = 0.98` |
| `psych_v3_dora_r32_neftune5` *(ref)* | 1.85% | 38.9% | 30.0% `[16.1, 43.9]` | **29.6%** | 8.7% | **5.6%** | **0.0%** | 52.5 s | `ref` |
| `psych_v3_lora_r16_attn`\*\* | 0.23% | 5.6% | 2.8% `[0.0, 8.3]` | 3.3% | 0.7% | 0.0% | 75.0% | 7.2 s | **`p < 0.01`** |
| `psych_v3_zero_shot_base` | 0.00% | 5.6% | 2.2% `[0.0, 6.7]` | 2.1% | 3.3% | 0.0% | 98.0% | 4.2 s | **`p < 0.01`** |

*\*Pre-`31c1daa` run: `kb_aug` was a no-op (reflects `rsLoRA` only). \*\*Pre-`31c1daa` run at `max_new_tokens=220` (7/18 mid-JSON truncations).*

**Pilot takeaway:** Zero-shot Qwen2.5-7B-Instruct hallucinates psychiatric categories (`98.0%` OOV, `0/3` moderate-risk recall), while DoRA `r=32` all-linear + NEFTune eliminates OOV (`0.0%`) and improves Sample-F1 by **+27.8 points (`p < 0.01`)**.

---

## 5. Database v3 Expansion (`121 → 312` M3, `51 → 97` M2)
Doubled Persian clinical personas (`5 → 10`) in [`generate_psychology_v3.py`](scripts/psychology_v3/generate_psychology_v3.py) and ran incremental multi-teacher Groq generation across 3 models (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) with JSON mode and per-model TPM/429 cooldowns:

- **Method 3 Narrative Dataset:** **`312` validated narratives** (2.58× expansion), **`32/32` DSM-5 categories covered** (`24` categories × 10, `8` categories × 9).
- **Narrative Length:** avg **`68.9` words** (`min=30`, `max=129`).
- **Teacher Model Mix (M3):** `openai/gpt-oss-120b`: **163**, `openai/gpt-oss-20b`: **98**, `qwen/qwen3.8-27b`: **51**.
- **Risk Distribution (M3):** `low`: **244**, `moderate`: **58**, `high_crisis`: **10** | **Sub-clinical controls:** **30** (`10` each).
- **Zero-Leakage Iterative Multi-Label Stratified Splits (`70/15/15`):**
  - `train`: **`218`** (`32/32` primary, `7` high-crisis, `40` moderate, `19` sub-clinical primary) — **`+35`** KB aug examples when `augment_train_with_kb=True`.
  - `val`: **`47`** (`27/32` primary, `2` high-crisis, `10` moderate, `4` sub-clinical primary).
  - `test`: **`47`** (`27/32` primary, `1` high-crisis, `8` moderate, `7` sub-clinical primary — up from `0`!).
- **Quality & Safety Audit:** **`0`** verbatim disorder-name leaks, **`0`** train/val/test overlaps across all 3 pairs, **`0`** harmful-content flags across all `33` crisis-screening entries (`10` M3 + `23` M2).
- **Method 2 Mental-Health Workflow Intents:** **`97` rows** (`coping_and_psychoeducation`: 25, `duration_or_severity_inquiry`: 25, `symptom_screening`: 24, `crisis_risk`: 23).

*(Note: For final Q1/Q2 journal submission, consider one further pass with `--per-disorder 20` → `~640` rows / `~96` test rows for tighter 95% CIs and `crisis_support ≥ 3`, plus human clinician spot-checking of ~50 test samples.)*

---

## 6. New Kaggle Notebook (`advanced_medical_lora_kaggle_dsm5.ipynb`)
Created a clean **17-cell Kaggle-native notebook** ([`advanced_medical_lora_kaggle_dsm5.ipynb`](advanced_medical_lora_kaggle_dsm5.ipynb)) with **zero Colab / Google Drive dependencies** (all 17 cells AST-verified):
- Pins `CUDA_VISIBLE_DEVICES=0` so Kaggle's dual-T4 (`T4 x2`) never splits a 4-bit QLoRA/DoRA model across GPUs.
- Sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before `import torch`.
- Clones/pulls `feat/psychology-v3-dsm5` into `/kaggle/working/lora-medical-finetuning` and verifies pinned `transformers==4.45.2` + `trl==0.8.6`.
- Reads optional `WANDB_API_KEY` and `HF_TOKEN` from **Kaggle Secrets** (`kaggle_secrets.UserSecretsClient()`), falling back cleanly to `report_to='none'`.
- Includes every `31c1daa` fix: working v3 `"disorders"` KB augmentation (`+35` rows on the `218`-row train split), `TrainBS=1x16=16 | EvalBS=1`, `max_new_tokens=320`, `gt_risk_flag`/`pred_risk_flag` CSV logging, `"N/A"` zero-support metrics, dynamic LaTeX ablation caption, and `zero_shot_base` support in the eval reloader (also searches `/kaggle/input/**/final_model_*`).
- Saves `paper_artifacts_bundle_{EXPERIMENT_NAME}.zip` directly to **`/kaggle/working/`** for one-click download from Kaggle's **Output** tab.
- Includes an optional disabled-by-default toggle (`PUSH_RESULTS_TO_GITHUB = False`) that pushes only lightweight `paper_artifacts/` results (never large adapter weights) to a `results/kaggle-{EXPERIMENT_NAME}` branch using Kaggle Secret `GITHUB_TOKEN`.

### How to Run the Core 4 Ablation on Kaggle
1. Import [`advanced_medical_lora_kaggle_dsm5.ipynb`](advanced_medical_lora_kaggle_dsm5.ipynb) into Kaggle (or upload from GitHub branch `feat/psychology-v3-dsm5`).
2. Set **Settings → Accelerator: `GPU T4 x2`** (or `GPU P100`), **Internet: `ON`**.
3. *(Optional)* Add Kaggle Secrets: `WANDB_API_KEY`, `HF_TOKEN`, and (only if auto-pushing results) `GITHUB_TOKEN`.
4. Set `ACTIVE_PRESET` in **Cell 5** and run all cells once for each of the 4 core presets:
   - `zero_shot_base` *(eval only, fast)*
   - `lora_r16_attn` *(fastest training baseline)*
   - `dora_r32_neftune5` *(main reference model)*
   - `dora_r32_neftune5_kb_aug` *(DoRA + rsLoRA + working `+35` KB augmentation)*
5. Download `paper_artifacts_bundle_psych_v3_*.zip` from the **Output** tab (or turn on `PUSH_RESULTS_TO_GITHUB = True` in the last cell to push `paper_artifacts/` straight to GitHub).
