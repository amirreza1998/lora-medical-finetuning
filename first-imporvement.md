# First Improvement: Database v2 Curation, 3-Way Synthetic Data Pipeline & Multi-Provider Expansion

This document summarizes all changes, fixes, quality assessments, and new files added to build **Database v2**—a canonical, leakage-free medical knowledge base and multi-label query suite—along with a reproducible 3-way synthetic data generation pipeline and multi-provider clinical dataset expansion.

---

## 1. Problems Identified in v1
An automated audit of the original v1 dataset ([`multi_intent_disease_queries(method3).json`](database/intent_instruction_datasets/multi_intent_disease_queries(method3).json)) and knowledge base ([`merged_diseases_extended.json`](database/disease_knowledge_base/merged_diseases_extended.json)) revealed:
1. **Severe Duplication & Train/Test Leakage:** Out of 2,454 rows in Method 3, only **831** were unique queries (**66.14% duplication rate**), causing **78.8%** train/test leakage under random splitting.
2. **Conflicting Labels:** 31 duplicated queries had conflicting or reordered disease lists.
3. **Corrupted & Mixed-Script Labels:** Labels contained Latin characters inside Persian words (e.g., `پرکاری تIROئید`, `هیپوتIROئیدیسم`, `سرطان تIROئید`) and mistranslations (`"تب و تابوت"` instead of `"سل"`, `"تست تودرکولین"` instead of `"تست توبرکولین"`).
4. **Out-of-KB Drift:** 49.17% of disease mentions in Method 3 did not match the 120-disease KB, and HIV/AIDS was duplicated as two separate KB entries.
5. **Rigid Cardinality & Class Imbalance:** Every sample in v1 had exactly 3 diseases (`min=3, max=3`), and ~40 KB diseases had zero or near-zero coverage while common diseases dominated.
6. **Script Bugs:** `scripts/prompt_generator.py` had a syntax error (`conversation_styles_persian` using `[]` instead of `{}`) and an undefined `conv_style` variable.

---

## 2. Quality Assessment & Hardening During Multi-Provider Generation

After testing the API endpoints and launching multi-provider synthetic generation with **Google Gemini** (`generativelanguage.googleapis.com/v1beta/openai/`, model `gemini-3.5-flash-lite`) and **OpenRouter** (`openrouter.ai/api/v1`, model `openai/gpt-4o-mini`):

1. **Label Leakage Detection & Zero-Leakage Gate:**
   - *"I caught an important quality issue while inspecting the first batch: 73/164 Gemini samples and 17/72 OpenRouter samples mentioned the target disease name directly inside the patient's query (label leakage)."*
   - **Fix Applied:** Hardened [`format_generation_prompt`](scripts/data_generation/generation_core.py) with an unconditional prohibition against mentioning any Persian or English target disease name inside the patient query, and added a programmatic **Zero Disease-Name Leakage Gate** inside [`validate_and_filter_batch`](scripts/data_generation/generation_core.py) that checks each query against canonical disease names, parenthetical short forms, and all `aliases_persian`.
2. **Symptom-Disease Correspondence & `clinical_evidence` Completeness Gate:**
   - Prompted models with full clinical context per disease (category, age/sex constraints, up to 7 key symptoms, diagnostic methods, and medicines) and required a `clinical_evidence` mapping from each predicted disease to the explicit symptoms mentioned in the query.
   - During post-generation inspection, `openai/gpt-4o-mini` occasionally omitted symptoms for 1–2 diseases in multi-label scenarios (producing empty `clinical_evidence: []` arrays).
   - **Fix Applied:** Added a **Non-Empty Clinical Evidence Gate** inside [`validate_and_filter_batch`](scripts/data_generation/generation_core.py) rejecting any sample where any target disease lacks grounded symptom evidence (filtering 41 ungrounded OpenRouter rows down to **77** fully grounded samples).
3. **Provider Quality Comparison:**
   - **Google Gemini (`gemini-3.5-flash-lite`):** Produced natural, clinically coherent Persian narratives with complete symptom-to-disease mapping (**+169** validated unique rows in [`database/v2/generated_api_gemini.json`](database/v2/generated_api_gemini.json)).
   - **OpenRouter (`openai/gpt-4o-mini`):** Functional, with higher rejection rate on strict multi-label clinical evidence grounding (**+77** validated unique rows in [`database/v2/generated_api_openrouter.json`](database/v2/generated_api_openrouter.json)).
   - **Xingchi Relay (`api.xingchiapi.com/v1`):** Rejected standard Python API synthesis calls (`400 chat_completions_disabled` on `/v1/chat/completions`, `403 client_not_allowed` on `/v1/responses`).

---

## 3. Files Added & Modified

### New Pipeline Scripts (`scripts/data_pipeline/`)
- [`scripts/data_pipeline/persian_utils.py`](scripts/data_pipeline/persian_utils.py): Shared Persian/Arabic character normalization (`ی`/`ک`, digits, diacritics, ZWNJ), corruption fixes, and list deduplication.
- [`scripts/data_pipeline/build_knowledge_base_v2.py`](scripts/data_pipeline/build_knowledge_base_v2.py): Cleans v1 KB entries, merges duplicate HIV/AIDS entries, integrates `treatment_and_medicine.json`, adds `disease_id` (`DIS_001`–`DIS_164`), `specialty`, `age_group`, `sex_specificity`, `aliases_persian`, and 42 curated clinical conditions.
- [`scripts/data_pipeline/curate_database_v2.py`](scripts/data_pipeline/curate_database_v2.py): Deduplicates Method 3 (`2,454 -> 831`) and Method 2 (`965 -> 875`), resolves conflicting duplicate labels via majority vote + KB symptom overlap, maps all labels to canonical KB v2 names, and performs iterative multi-label stratified **70% / 15% / 15%** (`train` / `val` / `test`) splitting with **0.0% leakage**.
- [`scripts/data_pipeline/audit_database.py`](scripts/data_pipeline/audit_database.py): Compares v1 vs. v2 metrics and exports a JSON report and LaTeX table.

### New 3-Way Synthetic Data Generation Suite (`scripts/data_generation/`)
- [`scripts/data_generation/generation_core.py`](scripts/data_generation/generation_core.py): Shared `ClinicalScenarioPlanner` (deficit-prioritized sampling for rare diseases, 1–4 variable disease cardinality, demographic coherence), clinically grounded prompt builder with `clinical_evidence`, and `validate_and_filter_batch` (closed-vocabulary KB mapping, sex-conflict rejection, target disease-name leakage rejection, `clinical_evidence` completeness check, and Jaccard near-duplicate filtering).
- [`scripts/data_generation/generate_via_api.py`](scripts/data_generation/generate_via_api.py): **Way 1** — OpenAI-compatible API generator (supports Google Gemini, OpenRouter, OpenAI, Groq, xAI Grok, or local vLLM via `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`).
- [`scripts/data_generation/generate_via_local_llm.py`](scripts/data_generation/generate_via_local_llm.py): **Way 2** — Local/Colab GPU generator using open-weights models (`Qwen/Qwen2.5-14B-Instruct` in 4-bit NF4).
- [`scripts/data_generation/generate_prompt_batches.py`](scripts/data_generation/generate_prompt_batches.py): **Way 3 (Part A)** — Generates deficit-targeted prompt batches under `prompts/v2_batches/` for Web UIs (ChatGPT, Claude, Grok).
- [`scripts/data_generation/ingest_webui_batches.py`](scripts/data_generation/ingest_webui_batches.py): **Way 3 (Part B)** — Validates, canonicalizes, and merges Web UI, Gemini/OpenRouter API, and local LLM outputs into unified `database/v2/splits/`.

### New Database v2 Artifacts (`database/v2/` & `prompts/v2_batches/`)
- [`database/v2/disease_knowledge_base_v2.json`](database/v2/disease_knowledge_base_v2.json): 164 canonical diseases.
- [`database/v2/canonical_alias_map.json`](database/v2/canonical_alias_map.json): 287 normalized lookup keys mapping aliases/variants to canonical names.
- [`database/v2/method3_disease_queries_curated_v2.json`](database/v2/method3_disease_queries_curated_v2.json): 831 curated unique Method 3 baseline samples.
- [`database/v2/generated_api_gemini.json`](database/v2/generated_api_gemini.json): 169 zero-leakage, clinically grounded samples from `gemini-3.5-flash-lite`.
- [`database/v2/generated_api_openrouter.json`](database/v2/generated_api_openrouter.json): 77 zero-leakage, clinically grounded samples from `openai/gpt-4o-mini`.
- [`database/v2/method3_disease_queries_v2_merged.json`](database/v2/method3_disease_queries_v2_merged.json): Unified **1,077** unique samples covering **164/164 (100%)** KB diseases.
- [`database/v2/method2_intent_queries_curated_v2.json`](database/v2/method2_intent_queries_curated_v2.json): 875 curated unique Method 2 samples.
- `database/v2/splits/`: Zero-leakage `method3_train.json` (754), `method3_val.json` (162), `method3_test.json` (161), and `method2_train.json` (612), `method2_val.json` (131), `method2_test.json` (132).
- [`database/v2/database_audit_report.json`](database/v2/database_audit_report.json) & [`database/v2/dataset_comparison_table.tex`](database/v2/dataset_comparison_table.tex): Quantitative v1 vs. v2 comparison for the paper.
- [`database/v2/README.md`](database/v2/README.md): Documentation and reproduction commands for Database v2.
- `prompts/v2_batches/batch_001.txt` – `batch_005.txt`: 5 starter Web UI prompt batches (10 scenarios each).

### Modified Existing Files
- [`scripts/prompt_generator.py`](scripts/prompt_generator.py): Fixed `conversation_styles_persian` dict syntax (`{}` instead of `[]`) and added the missing `conv_style` parameter to `generate_prompt`.
- [`README.md`](README.md): Updated repository structure and added Database v2 & 3-way generation documentation.

---

## 4. Final Audit Results Summary (v1 vs. v2)

| Metric | Dataset v1 (Raw) | Dataset v2 (Curated + Expanded) |
| :--- | :---: | :---: |
| Canonical KB Diseases | 120 | **164** |
| KB Disease Coverage | 69 / 120 | **164 / 164 (100%)** |
| Total Samples (Method 3) | 2,454 | **1,077** |
| Unique Queries | 831 | **1,077** |
| Duplication Rate | 66.14% | **0.0%** |
| Out-of-KB Label Mentions | 49.17% | **0.0%** |
| Labels per Query (Min / Max / Avg) | 3 / 3 / 3.0 | **1 / 4 / 2.8** |
| Train/Test Leakage (Seed 42) | 78.8% | **0.0%** (`754 / 162 / 161` splits) |
