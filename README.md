
# Parameter-Efficient Fine-Tuning for Medical Multi-Intent Detection

This repository contains the code, datasets, and experimental pipelines for the fine-tuning of multilingual Large Language Models (LLMs) specifically adapted for the healthcare domain. The project focuses on multi-intent disease query resolution in low-resource environments using Parameter-Efficient Fine-Tuning (PEFT) techniques, primarily Low-Rank Adaptation (LoRA).

## 📖 Project Overview

General-purpose LLMs often struggle with complex, domain-specific medical queries where patients express multiple intents (e.g., describing symptoms, asking for medication side effects, and requesting an appointment in a single sentence). 

This project addresses this challenge by:
* **Generating a Synthetic Dataset:** Utilizing an ensemble of LLMs (Claude 3.5 Sonnet, GPT-4, Gemini) to compile a robust medical knowledge base and synthesize realistic, multi-intent patient-physician dialogues.
* **Parameter-Efficient Fine-Tuning:** Applying 4-bit Quantized LoRA (QLoRA) to the `CohereLabs/aya-23-8B` base model, allowing for efficient training on limited hardware (e.g., 2x T4 GPUs) while maintaining high precision.
* **Memory Optimization:** Implementing advanced memory management techniques including gradient checkpointing, expandable segments, and garbage collection to prevent CUDA out-of-memory errors during training.

## 📁 Repository Structure

```text
16-LLM-RAG-FINETUNE-MEDICAL/
├── prompts/                         # <-- NEW: Store text-based prompt generation outputs here
│   └── medical_conversation_prompts.txt
│
├── 1-DATABASE/                      
│   ├── disease_knowledge_base/        # Extracted disease facts, symptoms, and treatments
│   ├── intent_instruction_datasets/   # SFT datasets focusing on multi-intent conversational queries
│   └── README.md                      # Detailed documentation on dataset generation methodology
│
├── scripts/
│   ├── prompt_generator.py          # <-- NEW: Script to generate the prompt structures
│   ├── generate-diverse-data.ipynb    # Pipeline for generating complex, multi-symptom scenarios and varying demographics
│   ├── regenerate_diff_style.py       # Script to alter dialogue styles (e.g., formal, friendly, emergency)
│   ├── lora-fine-tune2.ipynb          # Primary fine-tuning notebook with LoRA configuration and memory optimization
│   └── improved_lora_fine_tune.py     # Enhanced training script featuring a MetricsCallback for real-time loss monitoring
│
└── requirements.txt                   # Project dependencies and environment requirements

```

## 🛠️ Key Components

### 1. Prompt Engineering (`scripts/prompt_generator.py`)
Before data synthesis, the `prompt_generator.py` script systematically constructs the foundational system prompts. It maps out specific patient personas, demographic variations, and conversation styles, outputting the configurations to `prompts/medical_conversation_prompts.txt`. This ensures high variability and strict structural guidelines for the LLMs during data generation.

### 2. Data Generation (`scripts/generate-diverse-data.ipynb` & `regenerate_diff_style.py`)
The synthetic data generation pipeline ingests the generated prompts to create diverse conversational data. It maps extracted medical facts to the defined personas(e.g., "concerned young patient", "elderly patient with multiple questions") and conversation types(e.g., "emergency situation", "treatment discussion"). Furthermore, `regenerate_diff_style.py` acts as a data augmentation tool to dynamically alter the dialogue style (e.g., rewriting a standard inquiry into an urgent emergency scenario), increasing the robustness of the fine-tuning dataset. also, Quality control functions ensure the generated dialogues maintain high medical accuracy and natural conversational flow.


### 3. LoRA Fine-Tuning (`scripts/improved_lora_fine_tune.py`)

To train the `aya-23-8B` model on 2x T4 GPUs (approx. 30GB VRAM total), the fine-tuning script employs aggressive memory optimizations:

* **Target Modules:** Targets the attention mechanism (`q_proj`, `k_proj`, `v_proj`, `o_proj`).
* **Quantization:** Uses `bitsandbytes` for 4-bit Normal Float (NF4) quantization with double quantization enabled.
* **Training Arguments:** Utilizes a batch size of 1 with gradient accumulation steps set to 32 (or 64 dynamically during OOM fallback) and cosine learning rate decay.

## 🚀 Quick Start & Installation

### 1. Environment Setup

This project uses Python 3.13.11. To set up the environment, create a virtual environment and install the required dependencies using the `requirements.txt` file located in the `scripts` directory:

```bash
# Clone the repository
git clone <repository-url>
cd 16-LLM-RAG-FINETUNE-MEDICAL

# Create and activate a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

```

### 2. Data Pipeline Execution

Run the data generation notebook to construct the instruction datasets from the raw knowledge base source files:

```bash
jupyter notebook scripts/generate-diverse-data.ipynb

```

*Note: Ensure you have configured your environment variables with the necessary API keys (OpenAI, Anthropic, or Gemini) before running.*

### 3. Fine-Tuning Execution

Execute the optimized training script to initiate the QLoRA training process. Make sure your Hugging Face authentication token is configured if accessing gated models:

```bash
python scripts/improved_lora_fine_tune.py

```

The final model weights will be saved into the `./final_medical_lora` directory. You can utilize the built-in inference execution blocks to run test queries against the model.

---

## 🧬 Database v2 & 3-Way Synthetic Data Pipeline (Latest)

To eliminate v1 data duplication (66.1%), train/test leakage (78.8%), and out-of-KB label drift (49.2%), a canonical **Database v2** pipeline has been added (see [`first-imporvement.md`](first-imporvement.md) and [`database/v2/README.md`](database/v2/README.md) for full details):

- **Canonical Knowledge Base (`database/v2/disease_knowledge_base_v2.json`):** 164 standardized diseases with `disease_id`, `specialty`, `age_group`, `sex_specificity`, `aliases_persian`, and unified `medicines`/`treatments`.
- **Zero-Leakage Stratified Splits (`database/v2/splits/`):** Deduplicated Method 3 (831 unique queries) and Method 2 (875 unique queries) split 70/15/15 (`train` / `val` / `test`) with **0.0% query overlap**.
- **3-Way Synthetic Data Generation (`scripts/data_generation/`):**
  1. **API (`generate_via_api.py`):** OpenAI-compatible endpoint (`LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`).
  2. **Colab / Local GPU (`generate_via_local_llm.py`):** Open-weights `Qwen/Qwen2.5-14B-Instruct` in 4-bit NF4.
  3. **Web UI Prompt-Batching (`generate_prompt_batches.py` + `ingest_webui_batches.py`):** Deficit-targeted batches in `prompts/v2_batches/` with automated KB validation and deduplication.

## 📝 Authors

**Amirreza Kazemloo** 