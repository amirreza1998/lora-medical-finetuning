# Journal Paper Execution & Google Colab Pro Guide

This guide explains how to run the complete journal ablation suite in **Google Colab Pro** using [`advanced_medical_lora_server_disease_based.ipynb`](advanced_medical_lora_server_disease_based.ipynb) and export all publication figures, LaTeX tables, and statistical summaries for manuscript writing.

---

## 1. Which File to Run & How to Open It in Colab Pro

1. Go to [Google Colab](https://colab.research.google.com/) and select **File -> Open notebook -> GitHub**.
2. Enter `amirreza1998/lora-medical-finetuning` and open:
   - **`advanced_medical_lora_server_disease_based.ipynb`**
3. **Recommended Colab Pro Runtime Settings:**
   - **Best choice:** **NVIDIA A100 (40GB or 80GB VRAM)** + **High-RAM** (`Runtime -> Change runtime type`). Each 7B run finishes in ~3–5 minutes and supports `Qwen/Qwen2.5-14B-Instruct`.
   - **Good alternative:** **NVIDIA L4 (24GB VRAM)** — supports `bf16` and `per_device_train_batch_size=4` cleanly for all `Qwen/Qwen2.5-7B-Instruct` runs.
   - **Fallback:** **T4 (16GB VRAM)** — the notebook automatically scales down to `per_device_train_batch_size=2, gradient_accumulation_steps=8` (`fp16`), though A100/L4 is strongly recommended for native `bf16`.

*(Optional)* If you want Weights & Biases logging, add `WANDB_API_KEY` in Colab's **Secrets** panel (left sidebar key icon) before running Cell 2. If omitted, training runs cleanly offline with `report_to="none"`.

---

## 2. Recommended Journal Ablation Sequence (`ACTIVE_PRESET`)

In **Cell 5**, simply change `ACTIVE_PRESET` to run each experiment in order (do **not** re-run Cell 1 between runs in the same Colab session so all runs accumulate under `./paper_artifacts/runs/`):

| Order | `ACTIVE_PRESET` | Purpose in Journal Paper |
| :---: | :--- | :--- |
| **1** | `"zero_shot_base"` | Un-finetuned `Qwen2.5-7B-Instruct` baseline (training is skipped automatically) |
| **2** | `"lora_r16_attn"` | Parameter-budget baseline (LoRA `r=16`, attention projections only) |
| **3** | `"lora_r32_all"` | Architecture ablation: standard LoRA (`r=32`, all linear layers) |
| **4** | `"dora_r32_all"` | LoRA vs. DoRA (`use_dora=True`, NEFTune off) |
| **5** | `"dora_r32_neftune5"` | **Primary Model** (DoRA `r=32` + NEFTune $\alpha=5.0$) |
| **6** | `"dora_r32_neftune5_kb_aug"` | Long-tail KB grounding + rsLoRA ablation (train-only augmentation for rare diseases `<5` samples) |
| **7** | `"qwen14b_dora_r32_neftune5"` | *(A100 recommended)* Model scale ablation (`Qwen2.5-14B-Instruct`) |

> **Tip between runs in the same session:** Change `ACTIVE_PRESET` in Cell 5, then run **Cells 5 -> 6 -> 7 -> 8 -> 9 -> 10 -> 11 -> 25** (skip Cell 1 so you keep your accumulated `paper_artifacts/` folder, and skip Cell 19 unless restarting from a saved checkpoint).

---

## 3. What Artifacts Are Generated Automatically

When you run Cell 1 and Cell 25, the pipeline generates everything needed for a Q1/Q2 journal manuscript:

- **Dataset Overview (`paper_artifacts/figures/` & `paper_artifacts/tables/`):**
  - `fig1_dataset_v2_overview.pdf` & `.png` (300 DPI 4-panel figure: specialty coverage across splits, v1 vs. v2 quality/leakage audit, variable cardinality distribution, and data provenance)
  - `table2_specialty_distribution.tex` (18 clinical specialties across KB, Train, Val, Test)
- **Per-Run Artifacts (`paper_artifacts/runs/{ACTIVE_PRESET}/`):**
  - `{preset}_loss_curve.pdf` & `.png` (4-panel training/validation loss, perplexity, LR schedule, gradient norm)
  - `{preset}_training_latex_table.tex` & `{preset}_paper_training_summary.json` (exact trainable params %, wall time, VRAM, adapter MB)
  - `fig_eval_{preset}.pdf` & `.png` (4-panel dashboard: clinical metrics with **95% Bootstrap CIs**, **clinical error taxonomy**, **per-specialty F1**, and **cardinality calibration heatmap**)
  - `{preset}_eval_summary.json`, `{preset}_per_sample_scores.csv`, `{preset}_qualitative_cases.tex`
- **Cross-Experiment Synthesis (automatically rebuilt at the end of Cell 25):**
  - `paper_artifacts/tables/master_ablation_table.tex` (all runs compared with **95% CIs** and **paired bootstrap significance $p$-values** against `dora_r32_neftune5`)
  - `paper_artifacts/figures/fig_ablation_comparison.pdf` & `.png`
  - **`paper_artifacts_bundle.zip`** (and automatically copied to Google Drive if Cell 14 was mounted)

---

## 4. How to Send Outputs Back for Manuscript Writing

1. After finishing your runs, mount Google Drive (Cell 14) or open Colab's left **Files** panel (`/content/lora-medical-finetuning/`).
2. Download **`paper_artifacts_bundle.zip`** (it contains all figures, LaTeX tables, JSON summaries, and per-sample CSVs).
3. Upload `paper_artifacts_bundle.zip` in our conversation — we can then inspect every exact score, $p$-value, error taxonomy, and qualitative case to draft the complete journal paper (Introduction, Methodology, Dataset v2 Curation, Experimental Setup, Results, Ablations, Error Analysis, and LaTeX tables).
