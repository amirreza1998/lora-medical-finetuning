# Database v3 — DSM-5 Psychology Screening & Differential Diagnosis Suite

This branch (`feat/psychology-v3-dsm5`) extends the pipeline from somatic medicine (tagged at `v2.0-medical-dora` on `main`) to **Persian DSM-5-aligned psychological disorder screening and differential reasoning**.

## Key Upgrades over Somatic v2
1. **DSM-5 Knowledge Base (`disorder_knowledge_base_v3.json`):** 32 canonical entries (`PSY_001`–`PSY_032`) including `dsm5_code` (ICD-10-CM), `core_symptoms`, `duration_criteria`, `severity_indicators`, `common_comorbidities`, `differential_exclusions`, `is_crisis_risk`, and **3 sub-clinical negative controls** (`استرس موقعیتی طبیعی`, `سوگ طبیعی`, `اضطراب امتحان خفیف`).
2. **Colloquial → Clinical Persian Map (`canonical_alias_map_v3.json`):** 139 disorder alias lookup keys + 22 colloquial Persian metaphorical expression mappings (e.g., «دلم گرفته و حوصله هیچی رو ندارم» → `بی‌لذتی (Anhedonia)`).
3. **Long-Form Narrative Complaints (`method3_dsm5_queries_v3.json`):** Multi-teacher synthesis (`openai/gpt-oss-120b`: 163, `openai/gpt-oss-20b`: 98, `qwen/qwen3.8-27b`: 51 via Groq API; **312** validated rows covering **32/32** categories with `9–10` rows each, **0** disorder-name leaks, **0** train/val/test overlaps, **0** crisis safety flags) mirroring the *Zhixin* narrative paradigm with explicit duration cues, structured JSON targets (`primary_hypothesis`, `differential_disorders`, `missing_info`, `risk_flag`), and **zero-leakage 70/15/15 stratified splits** (`splits/`: `218 / 47 / 47`; test split has `7` sub-clinical primary controls, `8` moderate-risk, and `1` high-crisis row).
4. **Mental-Health Workflow Intents (`method2_psych_intents_v3.json`):** **97** balanced rows across `coping_and_psychoeducation` (25), `duration_or_severity_inquiry` (25), `symptom_screening` (24), and `crisis_risk` (23).
5. **External Datasets Registry (`external_datasets_registry.json`):** References *Zhixin (2026)*, *MHINDR (2025)*, *DAIC-WOZ / E-DAIC*, *Reddit Mental Health*, *Farsi Mental State (2025)*, and *Multilingual Mental Health NLP Collection* with toggleable loaders.

## Notebook Feature Toggles (`advanced_medical_lora_server_disease_based.ipynb`, Cell 9)
```python
USE_PSYCHOLOGY_V3 = True              # True: DSM-5 Psychology v3 | False: Somatic Medical v2
ENABLE_DSM5_STRUCTURED_OUTPUT = True  # True: Primary/Differential/MissingInfo/RiskFlag JSON | False: flat list
ENABLE_DSM5_RAG = False               # True: inject top-3 DSM-5 KB criteria into prompt (Zhixin-style)
INCLUDE_SUBCLINICAL_NEGATIVES = True  # True: keep normal stress / grief / exam anxiety controls
INCLUDE_CRISIS_INTENT = True          # True: keep high_crisis safety-screening cases
INCLUDE_METHOD2_INTENTS = False       # True: mix in Method 2 workflow intent samples
USE_EXTERNAL_DATASETS = False         # True: load user-downloaded CSV/JSON external datasets
EXTERNAL_DATASET_FILES = []           # e.g., ["./database/external/farsi_mental_state.csv"]
```

## Regenerating / Expanding
```bash
python3 scripts/psychology_v3/build_psychology_kb_v3.py
python3 scripts/psychology_v3/generate_psychology_v3.py --per-disorder 10 --batch-size 4 --intents-per-class 30
```
