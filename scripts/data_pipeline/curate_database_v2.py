"""Curate, canonicalize, deduplicate, and stratify-split v1 datasets into Database v2.

Eliminates duplicate rows, resolves conflicting duplicate labels using
KB symptom-overlap + majority vote, maps all disease names to canonical
KB v2 IDs/names, and produces zero-leakage 70/15/15 train/val/test splits.
"""

from __future__ import annotations

import collections
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from persian_utils import canonical_lookup_key, normalize_persian_text

REPO_ROOT = Path(__file__).resolve().parents[2]
KB_V2_PATH = REPO_ROOT / "database" / "v2" / "disease_knowledge_base_v2.json"
ALIAS_MAP_PATH = REPO_ROOT / "database" / "v2" / "canonical_alias_map.json"
M1_V1_PATH = REPO_ROOT / "database" / "intent_instruction_datasets" / "conversation_based_intend_database(method1).json"
M2_V1_PATH = REPO_ROOT / "database" / "intent_instruction_datasets" / "intend_database(method2).json"
M3_V1_PATH = REPO_ROOT / "database" / "intent_instruction_datasets" / "multi_intent_disease_queries(method3).json"
OUT_DIR = REPO_ROOT / "database" / "v2"


def load_kb() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    with open(KB_V2_PATH, "r", encoding="utf-8") as f:
        kb_data = json.load(f)
    with open(ALIAS_MAP_PATH, "r", encoding="utf-8") as f:
        alias_map = json.load(f)
    by_name = {d["name_persian"]: d for d in kb_data["diseases"]}
    return by_name, alias_map


def _symptom_overlap_score(query: str, disease_entry: Dict[str, Any]) -> int:
    q_tokens = set(canonical_lookup_key(query).split())
    score = 0
    for sym in disease_entry.get("symptoms", []):
        sym_tokens = {t for t in canonical_lookup_key(sym).split() if len(t) > 2}
        score += len(q_tokens & sym_tokens)
    return score


def resolve_canonical_diseases(
    raw_labels: List[str],
    alias_map: Dict[str, str],
) -> Tuple[List[str], List[str]]:
    mapped: List[str] = []
    dropped: List[str] = []
    seen: Set[str] = set()
    for lbl in raw_labels:
        k = canonical_lookup_key(lbl)
        canon = alias_map.get(k)
        if canon:
            if canon not in seen:
                mapped.append(canon)
                seen.add(canon)
        else:
            dropped.append(lbl)
    return mapped, dropped


def iterative_multilabel_split(
    records: List[Dict[str, Any]],
    label_key: str = "diseases",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Greedy iterative multi-label stratified 3-way split (train/val/test)."""
    rng = random.Random(seed)
    n = len(records)
    target_counts = {
        "train": int(round(n * train_ratio)),
        "val": int(round(n * val_ratio)),
        "test": n - int(round(n * train_ratio)) - int(round(n * val_ratio)),
    }

    # Count global label frequencies
    label_freq: collections.Counter[str] = collections.Counter()
    for rec in records:
        for lbl in rec[label_key]:
            label_freq[lbl] += 1

    # Sort records so rarest-label samples are assigned first (greedy stratification)
    indexed = list(enumerate(records))
    rng.shuffle(indexed)
    indexed.sort(key=lambda pair: min((label_freq[l] for l in pair[1][label_key]), default=9999))

    desired_per_label = {
        lbl: {
            "train": freq * train_ratio,
            "val": freq * val_ratio,
            "test": freq * (1.0 - train_ratio - val_ratio),
        }
        for lbl, freq in label_freq.items()
    }

    buckets: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    bucket_label_counts: Dict[str, collections.Counter[str]] = {
        "train": collections.Counter(),
        "val": collections.Counter(),
        "test": collections.Counter(),
    }

    for _, rec in indexed:
        labels = rec[label_key]
        # Find rarest label in this record
        rarest_lbl = min(labels, key=lambda l: label_freq[l])

        # Eligible splits still below capacity
        available = [s for s in ("train", "val", "test") if len(buckets[s]) < target_counts[s]]
        if not available:
            available = ["train"]

        # Choose split with largest deficit for rarest_lbl (tie-break by overall capacity deficit)
        def score_split(split_name: str) -> Tuple[float, float]:
            lbl_deficit = desired_per_label[rarest_lbl][split_name] - bucket_label_counts[split_name][rarest_lbl]
            cap_ratio_rem = (target_counts[split_name] - len(buckets[split_name])) / max(1, target_counts[split_name])
            return (round(lbl_deficit, 4), cap_ratio_rem)

        chosen = max(available, key=score_split)
        buckets[chosen].append(rec)
        for l in labels:
            bucket_label_counts[chosen][l] += 1

    return buckets["train"], buckets["val"], buckets["test"]


def curate_method3(
    kb_by_name: Dict[str, Dict[str, Any]],
    alias_map: Dict[str, str],
) -> Dict[str, Any]:
    with open(M3_V1_PATH, "r", encoding="utf-8") as f:
        raw_utterances = json.load(f).get("Utterance", [])

    grouped: Dict[str, List[List[str]]] = collections.defaultdict(list)
    query_display: Dict[str, str] = {}
    dropped_labels: collections.Counter[str] = collections.Counter()

    for row in raw_utterances:
        q_raw = normalize_persian_text(row.get("query", ""))
        if not q_raw:
            continue
        q_key = canonical_lookup_key(q_raw)
        mapped, dropped = resolve_canonical_diseases(row.get("diseases", []), alias_map)
        for d in dropped:
            dropped_labels[d] += 1
        if not mapped:
            continue
        query_display.setdefault(q_key, q_raw)
        grouped[q_key].append(mapped)

    curated_records: List[Dict[str, Any]] = []
    conflicts_resolved = 0
    for idx, (q_key, label_lists) in enumerate(grouped.items(), start=1):
        query_text = query_display[q_key]
        unique_sets = {tuple(sorted(ls)) for ls in label_lists}
        if len(unique_sets) == 1:
            final_diseases = label_lists[0]
        else:
            conflicts_resolved += 1
            # Vote across duplicates + break ties with KB symptom overlap
            vote_counts: collections.Counter[str] = collections.Counter()
            for ls in label_lists:
                for d in ls:
                    vote_counts[d] += 1
            ranked = sorted(
                vote_counts.keys(),
                key=lambda d: (vote_counts[d], _symptom_overlap_score(query_text, kb_by_name[d])),
                reverse=True,
            )
            target_len = max(len(ls) for ls in label_lists)
            final_diseases = ranked[:target_len]

        disease_ids = [kb_by_name[d]["disease_id"] for d in final_diseases]
        specialties = sorted({kb_by_name[d]["specialty"] for d in final_diseases})
        curated_records.append({
            "id": f"M3_{idx:04d}",
            "query": query_text,
            "diseases": final_diseases,
            "disease_ids": disease_ids,
            "specialties": specialties,
            "num_diseases": len(final_diseases),
            "source": "method3_v1_curated",
        })

    train, val, test = iterative_multilabel_split(curated_records, label_key="diseases")

    # Verify zero query overlap across splits
    tr_keys = {canonical_lookup_key(r["query"]) for r in train}
    va_keys = {canonical_lookup_key(r["query"]) for r in val}
    te_keys = {canonical_lookup_key(r["query"]) for r in test}
    assert not (tr_keys & va_keys) and not (tr_keys & te_keys) and not (va_keys & te_keys), "Split leakage detected!"

    return {
        "raw_rows": len(raw_utterances),
        "unique_curated_rows": len(curated_records),
        "duplicates_removed": len(raw_utterances) - len(curated_records),
        "conflicts_resolved": conflicts_resolved,
        "dropped_unmappable_labels": dict(dropped_labels),
        "curated_records": curated_records,
        "splits": {"train": train, "val": val, "test": test},
    }


def curate_method2() -> Dict[str, Any]:
    with open(M2_V1_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f).get("Utterance", [])

    grouped: Dict[str, List[List[str]]] = collections.defaultdict(list)
    q_disp: Dict[str, str] = {}
    for row in raw:
        q = normalize_persian_text(row.get("query", ""))
        intents = [normalize_persian_text(i).replace(" ", "_") for i in row.get("intend", []) if i.strip()]
        if not q or not intents:
            continue
        qk = canonical_lookup_key(q)
        q_disp.setdefault(qk, q)
        grouped[qk].append(list(dict.fromkeys(intents)))

    records: List[Dict[str, Any]] = []
    for idx, (qk, ilists) in enumerate(grouped.items(), start=1):
        # Union weighted by frequency
        cnt = collections.Counter(i for il in ilists for i in il)
        merged_intents = [k for k, _ in cnt.most_common()]
        records.append({
            "id": f"M2_{idx:04d}",
            "query": q_disp[qk],
            "intend": merged_intents,
            "source": "method2_v1_curated",
        })

    train, val, test = iterative_multilabel_split(records, label_key="intend")
    return {
        "raw_rows": len(raw),
        "unique_curated_rows": len(records),
        "duplicates_removed": len(raw) - len(records),
        "curated_records": records,
        "splits": {"train": train, "val": val, "test": test},
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits_dir = OUT_DIR / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    kb_by_name, alias_map = load_kb()
    m3_res = curate_method3(kb_by_name, alias_map)
    m2_res = curate_method2()

    # Save Method 3 curated & splits (compatible with existing Utterance schema + metadata)
    with open(OUT_DIR / "method3_disease_queries_curated_v2.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": "2.0.0-curated",
                "metadata": {
                    "raw_rows": m3_res["raw_rows"],
                    "unique_rows": m3_res["unique_curated_rows"],
                    "duplicates_removed": m3_res["duplicates_removed"],
                    "conflicts_resolved": m3_res["conflicts_resolved"],
                    "dropped_unmappable_labels": m3_res["dropped_unmappable_labels"],
                },
                "Utterance": m3_res["curated_records"],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    for split_name, rows in m3_res["splits"].items():
        with open(splits_dir / f"method3_{split_name}.json", "w", encoding="utf-8") as f:
            json.dump({"Utterance": rows}, f, ensure_ascii=False, indent=2)

    # Save Method 2 curated & splits
    with open(OUT_DIR / "method2_intent_queries_curated_v2.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": "2.0.0-curated",
                "metadata": {
                    "raw_rows": m2_res["raw_rows"],
                    "unique_rows": m2_res["unique_curated_rows"],
                    "duplicates_removed": m2_res["duplicates_removed"],
                },
                "Utterance": m2_res["curated_records"],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    for split_name, rows in m2_res["splits"].items():
        with open(splits_dir / f"method2_{split_name}.json", "w", encoding="utf-8") as f:
            json.dump({"Utterance": rows}, f, ensure_ascii=False, indent=2)

    print("=== METHOD 3 CURATION SUMMARY ===")
    print(f"Raw rows: {m3_res['raw_rows']} -> Unique curated rows: {m3_res['unique_curated_rows']}")
    print(f"Duplicates removed: {m3_res['duplicates_removed']} | Conflicts resolved: {m3_res['conflicts_resolved']}")
    print(f"Dropped unmappable labels: {m3_res['dropped_unmappable_labels']}")
    print(
        f"Splits (zero leakage): train={len(m3_res['splits']['train'])}, "
        f"val={len(m3_res['splits']['val'])}, test={len(m3_res['splits']['test'])}"
    )

    print("\n=== METHOD 2 CURATION SUMMARY ===")
    print(f"Raw rows: {m2_res['raw_rows']} -> Unique curated rows: {m2_res['unique_curated_rows']}")
    print(f"Duplicates removed: {m2_res['duplicates_removed']}")
    print(
        f"Splits (zero leakage): train={len(m2_res['splits']['train'])}, "
        f"val={len(m2_res['splits']['val'])}, test={len(m2_res['splits']['test'])}"
    )


if __name__ == "__main__":
    main()
