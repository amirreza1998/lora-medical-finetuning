# Database v2 — Canonical Medical Knowledge Base & Multi-Label Query Suite

This directory contains the cleaned, canonicalized, and leakage-free **Database v2** artifacts built from the original v1 datasets and knowledge base.

## Key Improvements over v1

1. **Canonical Knowledge Base ([disease_knowledge_base_v2.json](file:///home/antigravity/amirreza1998/lora-medical-finetuning/database/v2/disease_knowledge_base_v2.json))**
   - **164 canonical diseases** with stable `disease_id` (`DIS_001`–`DIS_164`), `specialty`, `age_group`, `sex_specificity`, and `aliases_persian`.
   - Fixed v1 mistranslations and mixed-script corruptions (e.g., `"تب و تابوت"` -> `"سل"`, `"تIROئید"` -> `"تیروئید"`, `"تست تودرکولین"` -> `"تست توبرکولین"`).
   - Merged duplicate HIV/AIDS records and integrated `treatment_and_medicine.json` into unified `medicines` / `treatments` fields across all diseases.
   - Added 42 high-frequency clinical conditions from real-world queries so out-of-KB drift drops from **49.17%** to **0.00%**.

2. **Zero-Leakage Stratified Splits (`splits/`)**
   - Deduplicated Method 3 (`2,454 -> 831` unique queries) and Method 2 (`965 -> 875` unique queries), resolving conflicting duplicate labels via majority vote + KB symptom overlap.
   - Multi-label iterative stratified **70% train / 15% val / 15% test** splits (`splits/method3_train.json`, `splits/method3_val.json`, `splits/method3_test.json`) with **0.0% query overlap** across splits.

3. **3-Way Reproducible Synthetic Data Generation (`scripts/data_generation/`)**
   - **Way 1 — OpenAI-Compatible API (`generate_via_api.py`):** Supports OpenAI, Google Gemini (OpenAI-compatible endpoint), Groq, OpenRouter, Together AI, xAI Grok, or local vLLM via `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`.
   - **Way 2 — Open-Weights Colab / Local GPU (`generate_via_local_llm.py`):** Uses `Qwen/Qwen2.5-14B-Instruct` (or `7B`) in 4-bit NF4 on Colab L4/A100 without external API keys.
   - **Way 3 — Web UI Prompt-Batching + Auto-Validator (`generate_prompt_batches.py` + `ingest_webui_batches.py`):** Generates deficit-targeted prompt batches under `prompts/v2_batches/` for ChatGPT/Claude/Grok Web UIs and validates/merges responses from `prompts/v2_responses/`.

## Reproducing the Pipeline

```bash
# 1. Build canonical Knowledge Base v2
python scripts/data_pipeline/build_knowledge_base_v2.py

# 2. Curate, deduplicate, and split existing datasets
python scripts/data_pipeline/curate_database_v2.py

# 3. Expand dataset using any of the 3 generation backends:
# Way 1 (API):
export LLM_API_KEY="your-key"
export LLM_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"
export LLM_MODEL="gemini-2.5-flash"
python scripts/data_generation/generate_via_api.py --num-samples 500

# Way 2 (Colab/Local GPU):
python scripts/data_generation/generate_via_local_llm.py --model-name Qwen/Qwen2.5-14B-Instruct --num-samples 500

# Way 3 (Web UI Batches):
python scripts/data_generation/generate_prompt_batches.py --num-batches 10 --batch-size 10
python scripts/data_generation/ingest_webui_batches.py

# 4. Audit v1 vs v2 and export LaTeX comparison table
python scripts/data_pipeline/audit_database.py
```
