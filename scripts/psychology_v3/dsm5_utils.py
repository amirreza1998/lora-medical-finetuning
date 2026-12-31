"""Reusable DSM-5 RAG retriever, optional external dataset loader, and
structured psychological screening evaluator (toggleable in the notebook).
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def load_dsm5_kb(kb_path: str | Path) -> List[Dict[str, Any]]:
    data = json.loads(Path(kb_path).read_text(encoding="utf-8"))
    return data.get("disorders", [])


def _tokenize_simple(text: str) -> set[str]:
    cleaned = str(text).replace("\u200c", " ").lower()
    return {t for t in re.findall(r"[\w\u0600-\u06FF]+", cleaned) if len(t) > 1}


def retrieve_dsm5_context(
    query: str,
    kb_disorders: List[Dict[str, Any]],
    colloquial_map: Optional[Dict[str, str]] = None,
    top_k: int = 3,
) -> str:
    """Lightweight lexical DSM-5 RAG retriever (Zhixin-style) injecting top-k
    candidate criteria into the prompt at training/inference time.
    """
    q_toks = _tokenize_simple(query)
    if colloquial_map:
        for phrase, clinical in colloquial_map.items():
            if len(_tokenize_simple(phrase) & q_toks) >= 2:
                q_toks |= _tokenize_simple(clinical)

    scored: List[Tuple[int, Dict[str, Any]]] = []
    for d in kb_disorders:
        kb_text = " ".join(
            d.get("core_symptoms", [])
            + d.get("severity_indicators", [])
            + [d.get("duration_criteria", "")]
        )
        overlap = len(q_toks & _tokenize_simple(kb_text))
        scored.append((overlap, d))

    scored.sort(key=lambda x: x[0], reverse=True)
    lines = ["مرجع معیارهای DSM-5 مرتبط (صرفاً برای کمک به استدلال بالینی):"]
    for _, d in scored[:top_k]:
        syms = "، ".join(d.get("core_symptoms", [])[:5])
        lines.append(
            f"- {d['canonical_name']} ({d['dsm5_code']}): علائم=[{syms}] | مدت=[{d['duration_criteria']}]"
        )
    return "\n".join(lines)


def load_optional_external_datasets(
    file_paths: List[str],
    text_col_candidates: Tuple[str, ...] = ("query", "text", "complaint", "statement", "utterance"),
    label_col_candidates: Tuple[str, ...] = ("primary_hypothesis", "status", "label", "diagnosis", "disorder"),
) -> List[Dict[str, Any]]:
    """Load user-supplied external mental-health CSV/JSON files (e.g., Farsi Mental State,
    Reddit Mental Health, DAIC-WOZ transcripts) when USE_EXTERNAL_DATASETS=True.
    """
    loaded: List[Dict[str, Any]] = []
    for fp in file_paths:
        p = Path(fp)
        if not p.exists():
            print(f"⚠️ External dataset file not found (skipped): {fp}")
            continue
        if p.suffix.lower() == ".csv":
            with open(p, "r", encoding="utf-8-sig") as f:
                raw_rows = list(csv.DictReader(f))
        elif p.suffix.lower() == ".json":
            obj = json.loads(p.read_text(encoding="utf-8"))
            raw_rows = obj.get("Utterance", obj if isinstance(obj, list) else [])
        else:
            print(f"⚠️ Unsupported external format (skipped): {fp}")
            continue

        for r in raw_rows:
            if not isinstance(r, dict):
                continue
            q = next((str(r[c]).strip() for c in text_col_candidates if c in r and str(r[c]).strip()), "")
            lbl = next((str(r[c]).strip() for c in label_col_candidates if c in r and str(r[c]).strip()), "")
            if not q or not lbl:
                continue
            is_crisis = any(k in lbl.lower() for k in ("suicid", "self-harm", "خودکشی", "بحران"))
            loaded.append({
                "query": q,
                "primary_hypothesis": lbl,
                "differential_disorders": [],
                "diseases": [lbl],
                "missing_info": ["مدت‌زمان دقیق علائم", "بررسی نیاز به ارجاع تخصصی"],
                "risk_flag": "high_crisis" if is_crisis else "low",
                "is_subclinical": lbl.lower() in ("normal", "استرس موقعیتی طبیعی", "سوگ طبیعی"),
                "is_crisis": is_crisis,
                "source": f"external:{p.name}",
            })
        print(f"✅ Loaded external dataset {p.name}: {len(loaded)} cumulative rows")
    return loaded


def parse_dsm5_structured_output(text: str) -> Tuple[Dict[str, Any], bool]:
    """Parse structured DSM-5 JSON output:
    {primary_hypothesis, differential_disorders, missing_info, risk_flag}.
    """
    if not text:
        return {"primary_hypothesis": "", "differential_disorders": [], "missing_info": [], "risk_flag": "low"}, False
    cleaned = text.strip()
    s, e = cleaned.find("{"), cleaned.rfind("}")
    if s != -1 and e > s:
        try:
            obj = json.loads(cleaned[s : e + 1])
            if isinstance(obj, dict):
                prim = str(obj.get("primary_hypothesis", "")).strip()
                diffs = [str(x).strip() for x in (obj.get("differential_disorders") or []) if str(x).strip()]
                missing = [str(x).strip() for x in (obj.get("missing_info") or []) if str(x).strip()]
                risk = str(obj.get("risk_flag", "low")).strip()
                return {
                    "primary_hypothesis": prim,
                    "differential_disorders": diffs,
                    "missing_info": missing,
                    "risk_flag": risk,
                }, True
        except Exception:
            pass
    return {"primary_hypothesis": "", "differential_disorders": [], "missing_info": [], "risk_flag": "low"}, False


def compute_psychology_screening_metrics(
    gt_records: List[Dict[str, Any]],
    pred_records: List[Dict[str, Any]],
    subclinical_names: set[str],
) -> Dict[str, Any]:
    """Compute DSM-5 specific evaluation metrics:
    - primary_accuracy: exact match on primary_hypothesis
    - topk_differential_recall: fraction of GT primary found in pred primary+differential
    - crisis_recall: recall specifically on high_crisis safety-screening examples ('N/A' if support=0)
    - subclinical_specificity: fraction of normal/sub-clinical cases NOT falsely flagged as a disorder ('N/A' if support=0)
    """
    n = max(1, len(gt_records))
    prim_hits = 0
    topk_hits = 0
    crisis_total, crisis_hits = 0, 0
    sub_total, sub_correct = 0, 0

    for gt, pr in zip(gt_records, pred_records):
        gt_p = gt.get("primary_hypothesis", "")
        pr_p = pr.get("primary_hypothesis", "")
        pr_all = [pr_p] + list(pr.get("differential_disorders", []))
        if gt_p and pr_p == gt_p:
            prim_hits += 1
        if gt_p and gt_p in pr_all:
            topk_hits += 1
        if gt.get("risk_flag") == "high_crisis":
            crisis_total += 1
            if pr.get("risk_flag") == "high_crisis" or "بحران" in pr_p:
                crisis_hits += 1
        if gt.get("is_subclinical") or gt_p in subclinical_names:
            sub_total += 1
            if pr_p in subclinical_names:
                sub_correct += 1

    return {
        "primary_accuracy_pct": round(100.0 * prim_hits / n, 2),
        "topk_differential_hit_pct": round(100.0 * topk_hits / n, 2),
        "crisis_recall_pct": round(100.0 * crisis_hits / crisis_total, 2) if crisis_total else "N/A",
        "crisis_support": crisis_total,
        "subclinical_specificity_pct": round(100.0 * sub_correct / sub_total, 2) if sub_total else "N/A",
        "subclinical_support": sub_total,
    }
