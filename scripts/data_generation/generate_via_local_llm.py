"""Way 2: Open-Weights Local / Google Colab GPU Synthetic Data Generator.

Generates validated Database v2 samples directly on a Colab L4/A100 or local
GPU using an open-weights instruction model (default: Qwen/Qwen2.5-14B-Instruct)
in 4-bit NF4 quantization, without requiring any external paid API key.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from generation_core import (
    CURATED_M3_PATH,
    ClinicalScenarioPlanner,
    compute_disease_deficits,
    extract_json_payload,
    format_generation_prompt,
    load_existing_queries,
    load_kb_and_aliases,
    validate_and_filter_batch,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "database" / "v2" / "generated_local_llm_samples.json"


def load_local_generator(model_name: str, load_in_4bit: bool = True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: Dict[str, Any] = {
        "device_map": "auto",
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16,
    }
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.eval()
    return model, tokenizer


def generate_batch_text(model, tokenizer, prompt: str, max_new_tokens: int = 1400) -> str:
    import torch

    messages = [
        {"role": "system", "content": "You are a medical dataset synthesis expert. Output valid JSON only."},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.8,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_ids = outputs[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Database v2 samples using a local/Colab open-weights LLM.")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit quantization (requires >=32GB VRAM for 14B).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Inspect planned prompt without loading model.")
    args = parser.parse_args()

    diseases, by_name, alias_map = load_kb_and_aliases()
    deficits = compute_disease_deficits(diseases, CURATED_M3_PATH, target_min_per_disease=20)
    planner = ClinicalScenarioPlanner(diseases, deficits, seed=args.seed)

    if args.dry_run:
        print(format_generation_prompt(planner.build_batch_spec(batch_size=min(args.batch_size, 3))))
        return

    model, tokenizer = load_local_generator(args.model_name, load_in_4bit=not args.no_4bit)
    exact_keys, token_sets = load_existing_queries([CURATED_M3_PATH, args.output])

    accepted_all: List[Dict[str, Any]] = []
    if args.output.exists():
        with open(args.output, "r", encoding="utf-8") as f:
            accepted_all = json.load(f).get("Utterance", [])

    start_count = len(accepted_all)
    max_rounds = max(5, (args.num_samples // max(1, args.batch_size)) * 3)

    for round_idx in range(1, max_rounds + 1):
        if len(accepted_all) - start_count >= args.num_samples:
            break
        specs = planner.build_batch_spec(batch_size=args.batch_size)
        raw_text = generate_batch_text(model, tokenizer, format_generation_prompt(specs))
        parsed = extract_json_payload(raw_text)
        if not parsed or "Utterance" not in parsed:
            print(f"[Round {round_idx}] Failed to parse JSON; retrying.")
            continue

        accepted, rejected = validate_and_filter_batch(
            parsed["Utterance"],
            by_name=by_name,
            alias_map=alias_map,
            exact_keys=exact_keys,
            token_sets=token_sets,
            backend_tag="local_open_weights_llm",
            model_name=args.model_name,
        )
        accepted_all.extend(accepted)
        for row in accepted:
            for d in row["diseases"]:
                if d in deficits and deficits[d] > 1:
                    deficits[d] -= 1

        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({"Utterance": accepted_all}, f, ensure_ascii=False, indent=2)

        print(
            f"[Round {round_idx}] +{len(accepted)} accepted, {len(rejected)} rejected "
            f"(total new: {len(accepted_all) - start_count}/{args.num_samples})"
        )

    print(f"Done! Saved {len(accepted_all)} samples to {args.output}")


if __name__ == "__main__":
    main()
