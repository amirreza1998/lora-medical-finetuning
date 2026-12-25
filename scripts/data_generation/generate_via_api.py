"""Way 1: OpenAI-Compatible API Synthetic Data Generator for Database v2.

Supports any OpenAI-compatible provider (OpenAI, Google Gemini OpenAI-compat,
Groq, OpenRouter, Together AI, xAI Grok, or local vLLM/Ollama) via environment
variables:
  - LLM_API_KEY (or OPENAI_API_KEY)
  - LLM_BASE_URL (default: https://api.openai.com/v1)
  - LLM_MODEL    (default: gpt-4o-mini)

Never hardcodes secrets. Supports --dry-run to inspect planned prompts safely.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv() -> bool:
        return False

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
DEFAULT_OUT = REPO_ROOT / "database" / "v2" / "generated_api_samples.json"


def call_openai_compatible_chat(
    prompt: str,
    api_key: str,
    base_url: str,
    model: str,
    temperature: float = 0.85,
    timeout: int = 90,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a medical dataset synthesis expert. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"API HTTP {exc.code}: {body}") from exc


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Generate Database v2 samples via OpenAI-compatible API.")
    parser.add_argument("--num-samples", type=int, default=200, help="Target number of accepted samples to generate.")
    parser.add_argument("--batch-size", type=int, default=8, help="Scenarios per API call.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT, help="Output JSON path.")
    parser.add_argument("--base-url", type=str, default=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--model", type=str, default=os.getenv("LLM_MODEL", "gpt-4o-mini"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Print sample prompt and exit without calling API.")
    args = parser.parse_args()

    diseases, by_name, alias_map = load_kb_and_aliases()
    deficits = compute_disease_deficits(diseases, CURATED_M3_PATH, target_min_per_disease=20)
    planner = ClinicalScenarioPlanner(diseases, deficits, seed=args.seed)

    if args.dry_run:
        specs = planner.build_batch_spec(batch_size=min(args.batch_size, 3))
        print(format_generation_prompt(specs))
        return

    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "Missing LLM_API_KEY or OPENAI_API_KEY environment variable. "
            "Set it in your environment or .env file before running."
        )

    exact_keys, token_sets = load_existing_queries([CURATED_M3_PATH, args.output])
    accepted_all: List[Dict[str, Any]] = []
    if args.output.exists():
        with open(args.output, "r", encoding="utf-8") as f:
            accepted_all = json.load(f).get("Utterance", [])

    start_count = len(accepted_all)
    max_rounds = max(5, (args.num_samples // max(1, args.batch_size)) * 3)
    print(f"Starting API generation ({args.model} @ {args.base_url}), target +{args.num_samples} samples...")

    for round_idx in range(1, max_rounds + 1):
        if len(accepted_all) - start_count >= args.num_samples:
            break
        specs = planner.build_batch_spec(batch_size=args.batch_size)
        prompt = format_generation_prompt(specs)
        try:
            raw_text = call_openai_compatible_chat(prompt, api_key, args.base_url, args.model)
        except Exception as exc:
            print(f"[Round {round_idx}] API error: {exc}")
            time.sleep(3)
            continue

        parsed = extract_json_payload(raw_text)
        if not parsed or "Utterance" not in parsed:
            print(f"[Round {round_idx}] Invalid JSON output; skipping.")
            continue

        accepted, rejected = validate_and_filter_batch(
            parsed["Utterance"],
            by_name=by_name,
            alias_map=alias_map,
            exact_keys=exact_keys,
            token_sets=token_sets,
            backend_tag="api_openai_compat",
            model_name=args.model,
        )
        accepted_all.extend(accepted)
        # Update deficits dynamically so newly covered diseases yield priority to remaining rare ones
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
        time.sleep(1.0)

    print(f"Finished! Saved {len(accepted_all)} total API samples to {args.output}")


if __name__ == "__main__":
    main()
