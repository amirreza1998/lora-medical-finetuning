"""Way 3 (Part A): Structured Web UI Prompt-Batch Generator.

Generates balanced, deficit-targeted prompt batches under `prompts/v2_batches/`
that can be pasted into ChatGPT, Claude, or Grok Web UIs without API costs.
Use `ingest_webui_batches.py` to validate, canonicalize, and merge responses.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from generation_core import (
    CURATED_M3_PATH,
    ClinicalScenarioPlanner,
    compute_disease_deficits,
    format_generation_prompt,
    load_kb_and_aliases,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BATCH_DIR = REPO_ROOT / "prompts" / "v2_batches"
DEFAULT_RESP_DIR = REPO_ROOT / "prompts" / "v2_responses"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate structured prompt batches for Web UI LLM synthesis.")
    parser.add_argument("--num-batches", type=int, default=10, help="Number of prompt batch files to emit.")
    parser.add_argument("--batch-size", type=int, default=10, help="Scenarios per prompt batch.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_BATCH_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    diseases, _, _ = load_kb_and_aliases()
    deficits = compute_disease_deficits(diseases, CURATED_M3_PATH, target_min_per_disease=20)
    planner = ClinicalScenarioPlanner(diseases, deficits, seed=args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    DEFAULT_RESP_DIR.mkdir(parents=True, exist_ok=True)

    for b_idx in range(1, args.num_batches + 1):
        specs = planner.build_batch_spec(batch_size=args.batch_size)
        # Update deficits in memory so consecutive batches cover distinct rare diseases
        for s in specs:
            for d in s["target_diseases"]:
                name = d["name_persian"]
                if deficits[name] > 1:
                    deficits[name] -= 1
        prompt_text = format_generation_prompt(specs)
        out_file = args.output_dir / f"batch_{b_idx:03d}.txt"
        out_file.write_text(prompt_text, encoding="utf-8")

    print(f"Generated {args.num_batches} prompt batches ({args.batch_size} scenarios each) in {args.output_dir}")
    print(f"Save JSON responses into {DEFAULT_RESP_DIR} and run ingest_webui_batches.py to validate & merge.")


if __name__ == "__main__":
    main()
