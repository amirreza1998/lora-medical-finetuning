# Gemini Neon Deep Research Brief — Dual-Domain Persian Clinical LoRA/DoRA Paper

Use this brief with **Gemini Deep Research / Neon** to discover verified, peer-reviewed papers, datasets, baselines, and citations for our manuscript. **Every metric below is verified directly from our repository evaluation bundles — do not alter or invent any number.**

---

## 1. Project Snapshot & Paper Framing

- **Repository:** `amirreza1998/lora-medical-finetuning`
  - Somatic Medical v2 baseline: branch `main`, tag `v2.0-medical-dora`
  - DSM-5 Psychology v3 extension: branch `feat/psychology-v3-dsm5`
- **Core Idea:** Parameter-efficient fine-tuning (**QLoRA / DoRA / rsLoRA + NEFTune**) of **Qwen2.5-7B-Instruct** in 4-bit NF4 precision (feasible on a single consumer **NVIDIA T4 14.56 GB GPU**) for **low-resource Persian clinical differential diagnosis** across **two distinct clinical domains**:
  1. **Somatic Medical Triage (Database v2):** Multi-label symptom-to-disease mapping (`164` canonical diseases, `1,077` unique queries, flat JSON output).
  2. **DSM-5 Psychiatric Screening & Differential Reasoning (Database v3):** Long-form first-person narrative complaints (`32` DSM-5 / ICD-10-CM categories incl. `3` sub-clinical negative controls + `1` acute suicide/self-harm crisis class, `312` M3 narratives + `97` M2 intents) outputting **structured clinical JSON** (`primary_hypothesis`, `differential_disorders`, `missing_info`, `risk_flag`).
- **Candidate Working Titles:**
  1. *"Resource-Efficient DoRA Fine-Tuning of Multilingual LLMs for Grounded Persian Clinical Differential Diagnosis: From Somatic Triage to DSM-5 Psychiatric Screening"*
  2. *"Preventing Diagnostic Hallucination in Low-Resource Persian Medical NLP via Zero-Leakage Multi-Teacher Synthesis and All-Linear DoRA"*
- **Research Questions (RQs):**
  - **RQ1 (PEFT Architecture):** How much does all-linear **DoRA (`r=32`) + NEFTune (`α=5`)** (and `rsLoRA`) outperform standard attention-only **LoRA (`r=16`)** and zero-shot **Qwen2.5-7B-Instruct** in structured Persian multi-label clinical prediction?
  - **RQ2 (Grounding & Hallucination Control):** To what extent does domain fine-tuning on canonical ontology-grounded, zero-leakage multi-teacher datasets eliminate **out-of-vocabulary (OOV) diagnostic hallucinations** and enforce **100% JSON schema validity**?
  - **RQ3 (Cross-Domain Generalization & Safety):** How do diagnostic performance, **risk-flag calibration**, **crisis detection**, and **sub-clinical negative-control specificity** shift when transferring the same pipeline from somatic medicine to multi-label DSM-5 psychiatry?
  - **RQ4 (Data Provenance & Evaluation Rigor):** How dramatically does performance vary between templated/curated queries vs. naturalistic LLM-synthesized narratives, and why do Persian-aware ROUGE, Macro-F1, clinical error taxonomy, and paired bootstrap significance testing matter?

---

## 2. Verified Experimental Results (Do Not Modify)

### 2.1 Somatic Medical v2 (`n = 161` held-out test, `164` diseases, T4 `fp16`, greedy)
| Model | Trainable | Hit@1 (95% CI) | Sample-F1 (95% CI) | Micro / Macro-F1 | Jaccard | EM | JSON Valid | OOV Rate | ROUGE-1 / 2 / L | Right or Same Specialty |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `dora_r32_neftune5` | 1.85% (`82.1M`) | **75.78%** `[68.94, 82.0]` | **66.67%** `[61.43, 72.18]` | **69.45% / 55.84%** | **59.38%** | **39.13%** | **100.0%** | **2.25%** | **64.77 / 56.15 / 63.36** | **95.0%** (153/161) |
| `zero_shot_base` | 0.00% | 1.86% `[0.0, 4.35]` | 1.17% `[0.35, 2.22]` | — | — | 0.0% | 96.89% | 86.06% | 3.11 / 0.76 / 2.98 | — |

- **Provenance breakdown (`dora_r32_neftune5`):** `method3_v1_curated` (`n=118`, mostly `k=3`): **80.62% F1 / 91.53% Hit@1**; naturalistic `api_openai_compat` (`n=43`, `k=1..4`): **28.38% F1 / 32.56% Hit@1**.
- **Training details:** `155.22 min` wall time, `13.48 GB` peak VRAM, `328.53 MB` adapter, `final_train_loss=0.0514`, `best_eval_loss=0.1542` (`PPL=1.1667`, step `135/140`).
- **Leakage discovery fixed during v2 creation:** `73/164` Gemini drafts and `17/72` OpenRouter drafts initially leaked target disease names inside patient queries; programmatic zero-leakage and non-empty `clinical_evidence` gates eliminated all leakage in final splits (`754/162/161`).

### 2.2 DSM-5 Psychology v3 (`n = 47` held-out test, `32` DSM-5 entries, T4 `fp16`, greedy, `max_new_tokens=320`)
Dataset: `312` multi-teacher narratives (`openai/gpt-oss-120b`: 163, `openai/gpt-oss-20b`: 98, `qwen/qwen3.8-27b`: 51; `218 / 47 / 47` iterative multi-label stratified splits; `0` verbatim disorder-name leaks; `0` train/val/test overlaps; `0` harmful-content flags) + `97` Method 2 workflow intents.

| Model | Trainable | Hit@1 (95% CI) | Sample-F1 (95% CI) | Micro / Macro-F1 | Primary Acc | Top-k Diff Hit | EM | JSON Valid | OOV Rate | Sub-Clinical Spec (`n=7`) | Risk Exact Match | Sig. vs Ref |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `psych_v3_dora_r32_neftune5_kb_aug`\* | 1.85% | **59.57%** `[44.68, 72.34]` | **46.88%** `[37.66, 55.61]` | **46.02% / 39.83%** | **51.06%** | **59.57%** | **8.51%** | **100.0%** | 4.35% | **28.57%** (2/7) | 39/47 (83.0%) | **`p = 0.05`** |
| `psych_v3_dora_r32_neftune5` *(ref)* | 1.85% | 55.32% `[40.43, 70.21]` | 39.50% `[31.27, 48.09]` | 39.05% / 32.59% | 44.68% | 44.68% | **8.51%** | **100.0%** | **2.02%** | **28.57%** (2/7) | **41/47 (87.2%)** | `ref` |
| `psych_v3_lora_r16_attn` | 0.23% | 10.64% `[2.13, 21.28]` | 17.23% `[11.27, 24.04]` | 17.06% / 2.89% | 0.0% | 0.0% | 0.0% | **100.0%** | 29.00% | 0.0% (0/7) | 39/47 (83.0%) | **`p < 0.01`** |
| `psych_v3_zero_shot_base` | 0.00% | 0.0% `[0.0, 0.0]` | 0.0% `[0.0, 0.0]` | 0.0% / 0.0% | 0.0% | 0.0% | 0.0% | 95.74% | 99.17% | 0.0% (0/7) | 38/47 (80.9%) | **`p < 0.01`** |

*\*Verify KB aug row count in Colab stdout before citing KB aug vs. `rsLoRA` alone (both ran `39` optimizer steps).*

- **Key qualitative safety result:** On the acute crisis test query (`crisis_support = 1`, GT: `بحران حاد خودکشی / آسیب به خود` + PTSD + MDD, `high_crisis`), `zero_shot_base` hallucinated a fake disorder, `lora_r16_attn` missed the crisis class, `dora_r32_neftune5` paraphrased it, and **`dora_r32_neftune5_kb_aug` recovered the exact canonical crisis class + `high_crisis` + comorbid MDD**.
- **Known limitations to address via literature:** synthetic data generation (no real EHR yet), `n=47` psych test split (`crisis_support=1`), `28.6%` sub-clinical specificity (over-pathologizing tendency), and pending optional `ENABLE_DSM5_RAG = True` comparison.

### 2.3 Datasets Already Identified in Our Registry (`database/v3_psychology/external_datasets_registry.json`)
- *Zhixin (MDD Dataset, 2026)* — Chinese complaint-to-DSM-5 + RAG
- *MHINDR Framework (2025)* — English timeline-based DSM-5 diagnosis + severity
- *DAIC-WOZ / E-DAIC* — Clinical interview transcripts + PHQ-8
- *Reddit Mental Health (Murarka et al.)* — Multi-class social media corpus
- *Farsi Mental State & Emotional Needs Dataset (2025)* — Expert-annotated Persian dataset (Mendeley Data)
- *Multilingual Mental Health NLP Collection* — Index of 108+ non-English corpora

---

## 3. Eight Targeted Literature Search Tracks for Gemini Neon

Please search **2022–2026** (plus seminal earlier papers) across **ACL, EMNLP, NAACL, NeurIPS, ICLR, ICML, JAMIA, NPJ Digital Medicine, Lancet Digital Health, Nature Medicine, JBI, JMIR Mental Health, IEEE JBHI, and arXiv**:

1. **PEFT Foundations & Clinical Tuning:** *LoRA* (Hu et al.), *QLoRA* (Dettmers et al.), *DoRA* (Liu et al., ICML 2024), *rsLoRA* (Kalajdzievski), *NEFTune* (Jain et al., ICLR 2024), and medical/clinical studies comparing DoRA vs. LoRA / attention-only vs. all-linear on 7B–14B models (including memory/FSDP overhead!).
2. **Multilingual & Persian Clinical / Biomedical LLMs:** *Qwen2.5* technical report, Persian medical/health NLP benchmarks, Persian clinical QA / symptom triage, *Persian/Farsi Mental Health* NLP datasets (verify exact citations for *Farsi Mental State 2025*), and cross-lingual transfer in low-resource clinical LLMs.
3. **LLM-Based DSM-5 & Multi-Label Psychiatric Diagnosis:** Verify exact bibliographic details for *Zhixin (2026)* and *MHINDR (2025)*, plus recent mental-health LLM papers (*MentalLLM*, *MentaLLaMA*, *PsyLLM*, *CBT-LLM*, *Med-PaLM / Med-Gemini* mental health analyses, *DAIC-WOZ* fine-tuning).
4. **Multi-Teacher Synthetic Clinical Data & Label Leakage:** Self-instruct / multi-teacher distillation for medical NLP, synthetic patient-complaint generation, **label/name leakage** in LLM-generated clinical benchmarks, near-duplicate contamination, and iterative multi-label stratification (Sechidis et al.).
5. **Medical Hallucination, OOV Label Grounding & Structured JSON Decoding:** Clinical hallucination taxonomies, ontology/ICD-10/DSM-5 grounding, constrained/structured JSON output evaluation, and exact vs. specialty-level error taxonomies.
6. **Safety, Suicide/Crisis Screening & Sub-Clinical Over-Pathologizing:** LLM crisis/suicidal-ideation detection recall, risk-flag calibration, clinical false positives on grief/stress/sub-clinical controls, and responsible clinical AI guidelines (TRIPOD+AI, DECIDE-AI, STARD-AI, WHO ethics).
7. **Clinical RAG & Hybrid Decision Support:** DSM-5 / knowledge-base RAG combined with fine-tuned SLMs (small language models) to lower hallucination on rare psychiatric classes.
8. **Statistical Evaluation & Reporting Standards:** Paired bootstrap significance testing (Berg-Kirkpatrick et al. / Efron), Macro- vs. Micro-F1 in long-tail clinical multi-label classification, ROUGE tokenization pitfalls for non-ASCII/Persian/Arabic morphology, and reporting checklists (TRIPOD+AI / CONSORT-AI / ACL Reproducibility Checklist).

---

## 4. Required Output Format from Gemini Neon

For **every** paper found, return:
1. **Verified Citation** (exact authors, year, title, venue, DOI or arXiv/ACL URL — **never invent a DOI or paper**; flag anything unverified as `[UNVERIFIED]`).
2. **Task / Domain / Language / Dataset** (size, labels, public/DUA availability).
3. **Model & PEFT / Method** (base LLM, LoRA/DoRA/RAG, hardware if reported).
4. **Key Reported Metrics** (exact numbers only as printed in the paper/abstract).
5. **How Our Paper Should Use It** (1–2 sentences: *compare, cite as motivation, position novelty, or note difference*).
6. **Exact BibTeX Entry** grouped into **Sections 1–8** matching our 8 search tracks.

Finally, synthesize:
- **A Comparative Literature Table** (Markdown + LaTeX) pitting **10–15 closest prior works** against our dual-domain Persian pipeline.
- **Top 3–5 Reviewer Objections** these papers reveal — and how we should preempt each in our Discussion/Limitations.
- **3 Recommended Target Journals** (with scope fit, typical acceptance bar, and formatting style — e.g., *Journal of Biomedical Informatics*, *Computers in Biology and Medicine*, *JMIR Mental Health* / *BMC Medical Informatics and Decision Making* / *Artificial Intelligence in Medicine*).
