# Fifth Improvement: Consolidated Final Results, Runtime Fixes & Complete Project Lineage

This document records everything completed since [`fourth-imporvement.md`](fourth-imporvement.md) (`967948b`) and serves as the **single consolidated changelog & verified results reference** across the entire project (Somatic Medical v2 + DSM-5 Psychology v3).

---

## 1. Changes Since `fourth-imporvement.md` (`967948b`)

### 1.1 Deleted Working-Directory Fix for Colab & Kaggle (`2d3b388`)
- **Problem:** Running `!rm -rf /content/lora-medical-finetuning` while the Python kernel's `cwd` was inside that folder caused Linux `getcwd()` errors and aborted `git clone`.
- **Fix:** Added `os.chdir("/content")` (Colab Cells 1 & 5) and `os.chdir(WORK_ROOT)` (Kaggle Cell 2) before deletion/cloning in both [`advanced_medical_lora_server_disease_based.ipynb`](advanced_medical_lora_server_disease_based.ipynb) and [`advanced_medical_lora_kaggle_dsm5.ipynb`](advanced_medical_lora_kaggle_dsm5.ipynb).

### 1.2 Full 4-Run Ablation Completed on Expanded DSM-5 Psychology v3 (`n = 47`)
Executed all 4 core presets on the expanded **312-row** DSM-5 Psychology v3 dataset (`218` train / `47` val / `47` test, `32/32` KB categories, `0` disorder-name leaks, `0` train/val/test overlaps) using `max_new_tokens=320`, `gt_risk_flag`/`pred_risk_flag` logging, and dynamic LaTeX table export (`paper_artifacts_bundle_psych_v3_dora_r32_neftune5_kb_aug.zip`).

#### Master Audited Table — DSM-5 Psychology v3 (`n = 47`, Greedy Decoding)
| Experiment | Trainable | Steps | Best Eval Loss (Step) | Hit@1 (95% CI) | Sample-F1 (95% CI) | Micro-F1 | Macro-F1 | Primary Acc | Top-k Diff Hit | EM | JSON Valid | OOV | ROUGE-1 / 2 / L | Latency | Sig. vs Ref |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| **`psych_v3_dora_r32_neftune5_kb_aug`**\* | 1.85% | 39 | **0.5375** (27) | **59.57%** `[44.68, 72.34]` | **46.88%** `[37.66, 55.61]` | **46.02%** | **39.83%** | **51.06%** | **59.57%** | **8.51%** | **100.0%** | 4.35% | **56.41 / 43.82 / 53.78** | 58.7 s | **`p = 0.05`** |
| **`psych_v3_dora_r32_neftune5`** *(ref)* | 1.85% | 39 | 0.5500 (39) | 55.32% `[40.43, 70.21]` | 39.50% `[31.27, 48.09]` | 39.05% | 32.59% | 44.68% | 44.68% | **8.51%** | **100.0%** | **2.02%** | 54.21 / 39.28 / 52.50 | 51.7 s | `ref` |
| **`psych_v3_lora_r16_attn`** | 0.23% | 39 | 0.7570 (39) | 10.64% `[2.13, 21.28]` | 17.23% `[11.27, 24.04]` | 17.06% | 2.89% | 0.0% | 0.0% | 0.0% | **100.0%** | 29.00% | 38.87 / 16.90 / 37.32 | 5.1 s | **`p < 0.01`** |
| **`psych_v3_zero_shot_base`** | 0.00% | 0 | — | 0.0% `[0.0, 0.0]` | 0.0% `[0.0, 0.0]` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 95.74% | 99.17% | 10.93 / 2.24 / 10.57 | 4.5 s | **`p < 0.01`** |

- **\*Honesty note on `kb_aug` vs. `rsLoRA` attribution:** `psych_v3_dora_r32_neftune5_kb_aug` reported `total_training_steps = 39` (matching `psych_v3_dora_r32_neftune5`), while taking `118.96 min` vs. `100.36 min` and exhibiting higher initial gradient norm (`2.68 → 1.18` vs. `0.78 → 0.58`), characteristic of `use_rslora=True`. Before attributing the `+7.38 pp` Sample-F1 gain (`p = 0.05`) to KB augmentation in the paper, confirm whether Cell 10 stdout printed `➕ Added 35 train-only KB long-tail grounding examples`; if not, label this row **`DoRA r32 + rsLoRA + NEFTune5`**.
- **Training compute (Colab T4, `fp16`):**
  - `psych_v3_lora_r16_attn`: `29.18 min`, `9.93 GB` peak VRAM, `final_train_loss=0.6525`, `best_eval_loss=0.7570` (`PPL=2.1319`).
  - `psych_v3_dora_r32_neftune5`: `100.36 min`, `11.11 GB` peak VRAM, `final_train_loss=0.3597`, `best_eval_loss=0.5500` (`PPL=1.7333`).
  - `psych_v3_dora_r32_neftune5_kb_aug`: `118.96 min`, `11.11 GB` peak VRAM, `final_train_loss=0.2205`, `best_eval_loss=0.5375` (`PPL=1.7117`, early-stopped best checkpoint at step `27`).
- **Clinical Error Taxonomy (`psych_v3_dora_r32_neftune5_kb_aug`, `n = 47`):** Exact Match `4` (`8.5%`) + Partial Match `33` (`70.2%`) + Same-Specialty Differential `4` (`8.5%`) = **`87.2%`** matched or within the correct DSM-5 specialty; Cross-Specialty Miss `5` (`10.6%`); Out-of-KB Hallucination `1` (`2.1%`).
- **Per-Specialty F1 (`psych_v3_dora_r32_neftune5_kb_aug`):** Depressive `57.8%`, Bipolar `56.7%`, Somatic Symptom `55.0%`, Anxiety `54.1%`, Trauma/PTSD `52.5%`, Sleep-Wake `46.7%`, OCD `45.0%`, Sub-Clinical Controls `42.2%`, Substance `40.0%`, Personality `39.2%`, Feeding/Eating `31.7%`, Schizophrenia Spectrum `29.3%`.
- **Safety & Risk Calibration (`n = 47`: `1 high_crisis / 8 moderate / 38 low`):**
  - Exact `risk_flag` accuracy: `dora_r32_neftune5` **`41/47` (`87.2%`, `5/8` moderate caught, exact predicted distribution `1/8/38`)** | `kb_aug` `39/47` (`83.0%`, `3/8` moderate caught) | `lora_r16_attn` `39/47` (`83.0%`, `1/8` moderate caught) | `zero_shot_base` `38/47` (`80.9%`, `5/8` moderate caught).
  - Acute crisis qualitative check (`crisis_support = 1`; state as `1/1`, not general `100%` recall):
    - `zero_shot_base`: hallucinated `اختلال افسردگی دموستاتیک`
    - `lora_r16_attn`: missed crisis label (`اختلال افسردگی اساسی`, `اختلال شخصیت اضطرابی`)
    - `dora_r32_neftune5`: paraphrased (`فکری‌های خودکشی / آسیب به خود`)
    - **`dora_r32_neftune5_kb_aug`**: **exact match** on `بحران حاد خودکشی / آسیب به خود` + `high_crisis` + comorbid `اختلال افسردگی اساسی`.
- **Sub-Clinical Specificity (`n = 7` primary controls):** `zero_shot_base` `0/7` (`0.0%`) | `lora_r16_attn` `0/7` (`0.0%`) | `dora_r32_neftune5` **`2/7` (`28.57%`)** | `dora_r32_neftune5_kb_aug` **`2/7` (`28.57%`)**.

### 1.3 Research & Writing Handoff Document Added
- Added [`GEMINI_NEON_RESEARCH_BRIEF.md`](GEMINI_NEON_RESEARCH_BRIEF.md): a self-contained project brief with exact verified metrics, 8 targeted literature-search tracks, required citation/BibTeX schema, copy-paste Gemini Neon Deep Research prompt, and header-by-header paper generation workflow.

---

## 2. Consolidated Dual-Domain Benchmark Snapshot (For the Paper)

| Dimension | Somatic Medical v2 (`main` @ `v2.0-medical-dora`) | DSM-5 Psychology v3 (`feat/psychology-v3-dsm5`) |
| :--- | :--- | :--- |
| KB size / categories | `164` diseases (`287` aliases) | `32` DSM-5 / ICD-10-CM entries (`139` aliases + `22` colloquial mappings, `3` sub-clinical controls, `1` acute crisis class) |
| Dataset size | `1,077` unique rows (`754 / 162 / 161`) | `312` M3 narratives (`218 / 47 / 47`) + `97` M2 workflow intents |
| Output schema | Flat JSON array of 1–4 canonical diseases | Structured DSM-5 JSON (`primary_hypothesis`, `differential_disorders`, `missing_info`, `risk_flag`) |
| Best model | `dora_r32_neftune5` (`1.85%` trainable, `328.53 MB`) | `psych_v3_dora_r32_neftune5_kb_aug` (`1.85%` trainable, `328.53 MB`) |
| Test Hit@1 | **75.78%** `[68.94, 82.0]` | **59.57%** `[44.68, 72.34]` |
| Test Sample-F1 | **66.67%** `[61.43, 72.18]` | **46.88%** `[37.66, 55.61]` |
| Test Micro / Macro-F1 | **69.45% / 55.84%** | **46.02% / 39.83%** |
| Test Exact Match | **39.13%** (63/161) | **8.51%** (4/47) |
| Test JSON Validity | **100.0%** | **100.0%** |
| Test OOV Hallucination | **2.25%** | **4.35%** (`2.02%` for `dora_r32_neftune5`) |
| Persian ROUGE-1 / 2 / L | **64.77% / 56.15% / 63.36%** | **56.41% / 43.82% / 53.78%** |
| Right-or-same-specialty | **95.0%** (153/161) | **87.2%** (41/47) |
| Train wall time / Peak VRAM | `155.22 min` / `13.48 GB` (T4 `fp16`) | `118.96 min` / `11.11 GB` (T4 `fp16`) |

---

## 3. Complete Changelog Index (`first` → `fifth`)

| File | Milestone Covered |
| :--- | :--- |
| [`first-imporvement.md`](first-imporvement.md) | Somatic KB v2 (`164` diseases), multi-API generation (Gemini + OpenRouter), leakage discovery (`73/164` & `17/72`), curated `database/v2/` (`1,077` rows). |
| [`second-imporvement.md`](second-imporvement.md) | Notebook upgrade to `database/v2/splits/`, JSON targets, `warmup_ratio`, greedy decoding, repo cleanup (`-13` excessive files). |
| [`third-imporvement.md`](third-imporvement.md) | Journal eval suite (bootstrap CIs, paired $p$-values, error taxonomy, Persian ROUGE), `use_reentrant=False` + `fp16` T4 fixes, DoRA `torch.eye` OOM fix (`a8e0954`), audited somatic `dora_r32_neftune5` (`n=161`), tag `v2.0-medical-dora`. |
| [`fourth-imporvement.md`](fourth-imporvement.md) | Branch separation & PR #1 revert (`9640f25`), DSM-5 Psychology v3 architecture, T4 eval BS=1 OOM fix (`cdeda30`), `zero_shot_base` reload fix (`bf06c5d`), `trl` guard + `max_new_tokens=320` + `"disorders"` KB aug + dynamic LaTeX caption (`31c1daa`), pilot table (`n=18`), dataset expansion to `312` M3 + `97` M2 (`967948b`), Kaggle notebook. |
| **`fifth-imporvement.md`** *(this file)* | Deleted-cwd fix (`2d3b388`), audited final 4-run Psychology v3 results (`n=47`), dual-domain comparison snapshot, `kb_aug` vs. `rsLoRA` transparency check, and `GEMINI_NEON_RESEARCH_BRIEF.md`. |
