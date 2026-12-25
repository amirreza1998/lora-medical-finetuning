"""Way 3 (Part B) & Unified Merger: Validate Web UI JSON responses and/or merge
all generated sources (curated v1 + API + local LLM + Web UI) into final
zero-leakage Database v2 splits (`train.json`, `val.json`, `test.json`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PIPELINE_DIR = Path(__file__).resolve().parents[1] / "data_pipeline"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from curate_database_v2 import iterative_multilabel_split  # noqa: E402
from generation_core import (  # noqa: E402
    CURATED_M3_PATH,
    extract_json_payload,
    load_existing_queries,
    load_kb_and_aliases,
    validate_and_filter_batch,
)
from persian_utils import canonical_lookup_key  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
RESP_DIR = REPO_ROOT / "prompts" / "v2_responses"
V2_DIR = REPO_ROOT / "database" / "v2"


def ingest_webui_directory(
    resp_dir: Path,
    by_name: Dict[str, Dict[str, Any]],
    alias_map: Dict[str, str],
    exact_keys,
    token_sets,
    model_name: str,
) -> List[Dict[str, Any]]:
    accepted_total: List[Dict[str, Any]] = []
    if not resp_dir.exists():
        return accepted_total

    for path in sorted(resp_dir.glob("*")):
        if path.suffix.lower() not in (".json", ".txt", ".md"):
            continue
        raw_text = path.read_text(encoding="utf-8")
        payload = extract_json_payload(raw_text)
        if not payload or "Utterance" not in payload:
            print(f"[Skip] Could not parse JSON Utterance list in {path.name}")
            continue
        acc, rej = validate_and_filter_batch(
            payload["Utterance"],
            by_name=by_name,
            alias_map=alias_map,
            exact_keys=exact_keys,
            token_sets=token_sets,
            backend_tag="webui_prompt_batch",
            model_name=model_name,
        )
        accepted_total.extend(acc)
        print(f"[Ingested {path.name}] +{len(acc)} accepted, {len(rej)} rejected")
    return accepted_total


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Web UI responses and build unified Database v2 splits.")
    parser.add_argument("--webui-dir", type=Path, default=RESP_DIR)
    parser.add_argument("--webui-model", type=str, default="webui_manual_llm")
    args = parser.parse_args()

    _, by_name, alias_map = load_kb_and_aliases()
    exact_keys, token_sets = load_existing_queries([CURATED_M3_PATH])

    # 1. Start from curated v2 baseline
    combined: List[Dict[str, Any]] = []
    if CURATED_M3_PATH.exists():
        with open(CURATED_M3_PATH, "r", encoding="utf-8") as f:
            combined.extend(json.load(f).get("Utterance", []))

    # 2. Merge API and Local LLM generated files if present
    for extra_path in [
        V2_DIR / "generated_api_samples.json",
        V2_DIR / "generated_api_gemini.json",
        V2_DIR / "generated_api_openrouter.json",
        V2_DIR / "generated_local_llm_samples.json",
    ]:
        if extra_path.exists():
            with open(extra_path, "r", encoding="utf-8") as f:
                rows = json.load(f).get("Utterance", [])
            acc, _ = validate_and_filter_batch(
                rows,
                by_name=by_name,
                alias_map=alias_map,
                exact_keys=exact_keys,
                token_sets=token_sets,
                backend_tag=rows[0].get("source", extra_path.stem) if rows else extra_path.stem,
                model_name=rows[0].get("generator_model", "unknown") if rows else "unknown",
            )
            combined.extend(acc)
            print(f"[Merged {extra_path.name}] +{len(acc)} validated unique rows")

    # 3. Ingest Web UI response files
    webui_acc = ingest_webui_directory(
        args.webui_dir, by_name, alias_map, exact_keys, token_sets, args.webui_model
    )
    combined.extend(webui_acc)

    # Re-assign clean sequential IDs
    for idx, row in enumerate(combined, start=1):
        row["id"] = f"V2_{idx:05d}"

    # Build stratified 70/15/15 splits with zero query leakage
    train, val, test = iterative_multilabel_split(combined, label_key="diseases")
    tr_k = {canonical_lookup_key(r["query"]) for r in train}
    va_k = {canonical_lookup_key(r["query"]) for r in val}
    te_k = {canonical_lookup_key(r["query"]) for r in test}
    assert not (tr_k & va_k) and not (tr_k & te_k) and not (va_k & te_k), "Leakage detected!"

    out_all = V2_DIR / "method3_disease_queries_v2_merged.json"
    with open(out_all, "w", encoding="utf-8") as f:
        json.dump({"version": "2.0.0", "total_rows": len(combined), "Utterance": combined}, f, ensure_ascii=False, indent=2)

    splits_dir = V2_DIR / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in [("train", train), ("val", val), ("test", test)]:
        with open(splits_dir / f"method3_{name}.json", "w", encoding="utf-8") as f:
            json.dump({"Utterance": rows}, f, ensure_ascii=False, indent=2)

    print(f"\nUnified Database v2: {len(combined)} unique rows -> {out_all}")
    print(f"Splits updated: train={len(train)}, val={len(val)}, test={len(test)}")


if __name__ == "__main__":
    main()
