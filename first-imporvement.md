# First Improvement: Database v2 Curation & 3-Way Synthetic Data Pipeline

This document summarizes all changes, fixes, and new files added to build **Database v2**—a canonical, leakage-free medical knowledge base and multi-label query suite—along with a reproducible 3-way synthetic data generation pipeline.

---

## 1. Problems Identified in v1
An automated audit of the original v1 dataset ([`multi_intent_disease_queries(method3).json`](database/intent_instruction_datasets/multi_intent_disease_queries(method3).json)) and knowledge base ([`merged_diseases_extended.json`](database/disease_knowledge_base/merged_diseases_extended.json)) revealed:
1. **Severe Duplication & Train/Test Leakage:** Out of 2,454 rows in Method 3, only **831** were unique queries (**66.14% duplication rate**), causing **78.8%** train/test leakage under random splitting.
2. **Conflicting Labels:** 31 duplicated queries had conflicting or reordered disease lists.
3. **Corrupted & Mixed-Script Labels:** Labels contained Latin characters inside Persian words (e.g., `پرکاری تIROئید`, `هیپوتIROئیدیسم`, `سرطان تIROئید`) and mistranslations (`"تب و تابوت"` instead of `"سل"`, `"تست تودرکولین"` instead of `"تست توبرکولین"`).
4. **Out-of-KB Drift:** 49.17% of disease mentions in Method 3 did not match the 120-disease KB, and HIV/AIDS was duplicated as two separate KB entries.
5. **Script Bugs:** `scripts/prompt_generator.py` had a syntax error (`conversation_styles_persian` using `[]` instead of `{}`) and an undefined `conv_style` variable.

---

## 2. Files Added & Modified

### New Pipeline Scripts (`scripts/data_pipeline/`)
- [`scripts/data_pipeline/persian_utils.py`](scripts/data_pipeline/persian_utils.py): Shared Persian/Arabic character normalization (`ی`/`ک`, digits, diacritics, ZWNJ), corruption fixes, and list deduplication.
- [`scripts/data_pipeline/build_knowledge_base_v2.py`](scripts/data_pipeline/build_knowledge_base_v2.py): Cleans v1 KB entries, merges duplicate HIV/AIDS entries, integrates `treatment_and_medicine.json`, adds `disease_id` (`DIS_001`–`DIS_164`), `specialty`, `age_group`, `sex_specificity`, `aliases_persian`, and 42 curated clinical conditions.
- [`scripts/data_pipeline/curate_database_v2.py`](scripts/data_pipeline/curate_database_v2.py): Deduplicates Method 3 (`2,454 -> 831`) and Method 2 (`965 -> 875`), resolves conflicting duplicate labels via majority vote + KB symptom overlap, maps all labels to canonical KB v2 names, and performs iterative multi-label stratified **70% / 15% / 15%** (`train` / `val` / `test`) splitting with **0.0% leakage**.
- [`scripts/data_pipeline/audit_database.py`](scripts/data_pipeline/audit_database.py): Compares v1 vs. v2 metrics and exports a JSON report and LaTeX table.

### New 3-Way Synthetic Data Generation Suite (`scripts/data_generation/`)
- [`scripts/data_generation/generation_core.py`](scripts/data_generation/generation_core.py): Shared `ClinicalScenarioPlanner` (deficit-prioritized sampling for rare diseases, 1–4 variable disease cardinality, demographic coherence) and `validate_and_filter_batch` (closed-vocabulary KB mapping, sex-conflict rejection, Jaccard near-duplicate filtering).
- [`scripts/data_generation/generate_via_api.py`](scripts/data_generation/generate_via_api.py): **Way 1** — OpenAI-compatible API generator (supports OpenAI, Gemini, Groq, OpenRouter, xAI Grok, or local vLLM via `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`).
- [`scripts/data_generation/generate_via_local_llm.py`](scripts/data_generation/generate_via_local_llm.py): **Way 2** — Local/Colab GPU generator using open-weights models (`Qwen/Qwen2.5-14B-Instruct` in 4-bit NF4).
- [`scripts/data_generation/generate_prompt_batches.py`](scripts/data_generation/generate_prompt_batches.py): **Way 3 (Part A)** — Generates deficit-targeted prompt batches under `prompts/v2_batches/` for Web UIs (ChatGPT, Claude, Grok).
- [`scripts/data_generation/ingest_webui_batches.py`](scripts/data_generation/ingest_webui_batches.py): **Way 3 (Part B)** — Validates, canonicalizes, and merges Web UI, API, and local LLM outputs into unified `database/v2/splits/`.

### New Database v2 Artifacts (`database/v2/` & `prompts/v2_batches/`)
- [`database/v2/disease_knowledge_base_v2.json`](database/v2/disease_knowledge_base_v2.json): 164 canonical diseases.
- [`database/v2/canonical_alias_map.json`](database/v2/canonical_alias_map.json): 287 normalized lookup keys mapping aliases/variants to canonical names.
- [`database/v2/method3_disease_queries_curated_v2.json`](database/v2/method3_disease_queries_curated_v2.json) & [`database/v2/method3_disease_queries_v2_merged.json`](database/v2/method3_disease_queries_v2_merged.json): 831 curated unique Method 3 samples.
- [`database/v2/method2_intent_queries_curated_v2.json`](database/v2/method2_intent_queries_curated_v2.json): 875 curated unique Method 2 samples.
- `database/v2/splits/`: Zero-leakage `method3_train.json` (582), `method3_val.json` (125), `method3_test.json` (124), and `method2_train.json` (612), `method2_val.json` (131), `method2_test.json` (132).
- [`database/v2/database_audit_report.json`](database/v2/database_audit_report.json) & [`database/v2/dataset_comparison_table.tex`](database/v2/dataset_comparison_table.tex): Quantitative v1 vs. v2 comparison for the paper.
- [`database/v2/README.md`](database/v2/README.md): Documentation and reproduction commands for Database v2.
- `prompts/v2_batches/batch_001.txt` – `batch_005.txt`: 5 starter Web UI prompt batches (10 scenarios each).

### Modified Existing Files
- [`scripts/prompt_generator.py`](scripts/prompt_generator.py): Fixed `conversation_styles_persian` dict syntax (`{}` instead of `[]`) and added the missing `conv_style` parameter to `generate_prompt`.
- [`README.md`](README.md): Updated repository structure and added Database v2 & 3-way generation documentation.

---

## 3. Audit Results Summary (v1 vs. v2)

| Metric | Dataset v1 (Raw) | Dataset v2 (Curated) |
| :--- | :---: | :---: |
| Canonical KB Diseases | 120 | **164** |
| Total Samples (Method 3) | 2,454 | **831** |
| Unique Queries | 831 | **831** |
| Duplication Rate | 66.14% | **0.0%** |
| Out-of-KB Label Mentions | 49.17% | **0.0%** |
| Train/Test Leakage (Seed 42) | 78.8% | **0.0%** |
