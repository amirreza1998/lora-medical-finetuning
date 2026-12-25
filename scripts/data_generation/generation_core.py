"""Core clinical scenario planning, prompt building, validation, and deduplication
for Database v2 synthetic data generation (shared across all 3 backends).
"""

from __future__ import annotations

import collections
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_DIR = REPO_ROOT / "scripts" / "data_pipeline"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from persian_utils import canonical_lookup_key, normalize_persian_text  # noqa: E402

KB_V2_PATH = REPO_ROOT / "database" / "v2" / "disease_knowledge_base_v2.json"
ALIAS_MAP_PATH = REPO_ROOT / "database" / "v2" / "canonical_alias_map.json"
CURATED_M3_PATH = REPO_ROOT / "database" / "v2" / "method3_disease_queries_curated_v2.json"

PERSONAS: List[Dict[str, str]] = [
    {"id": "colloquial_young", "label": "جوان با بیان روزمره و محاوره‌ای تهرانی"},
    {"id": "anxious_urgent", "label": "بیمار نگران و مضطرب با علائم حاد"},
    {"id": "elderly_comorbid", "label": "سالمند یا همراه سالمند با چند مشکل همزمان"},
    {"id": "parent_pediatric", "label": "والدین نگران کودک یا نوزاد بیمار"},
    {"id": "educated_detailed", "label": "بیمار با سواد سلامت بالا و توصیف دقیق"},
    {"id": "low_literacy_brief", "label": "بیمار با دانش پزشکی محدود و جملات کوتاه"},
    {"id": "chronic_followup", "label": "بیمار مبتلا به بیماری مزمن که علائم جدید پیدا کرده"},
]

STYLES: List[str] = [
    "محاوره‌ای و طبیعی (مثل پیام چت به پزشک آنلاین)",
    "نیمه‌رسمی و شفاف (توصیف منظم علائم و مدت زمان)",
    "اورژانسی و کوتاه (جملات سریع و نگران)",
    "توصیفی با جزئیات زمانی (شروع، شدت و عوامل تشدیدکننده)",
    "سؤال ترکیبی درباره علائم و نگرانی از عوارض یا داروها",
]

SCENARIO_TYPES: List[str] = [
    "differential_diagnosis",    # Overlapping symptoms suggesting 2-3 candidate diseases
    "comorbidity_cooccurrence",  # Realistic co-existing conditions (e.g., DM2 + HTN + Neuropathy)
    "single_clear_case",         # 1 clear disease with realistic distractors/questions
    "medication_and_symptom",    # Patient mentions current drug/condition + new symptoms
]


def load_kb_and_aliases() -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, str]]:
    with open(KB_V2_PATH, "r", encoding="utf-8") as f:
        diseases = json.load(f)["diseases"]
    with open(ALIAS_MAP_PATH, "r", encoding="utf-8") as f:
        alias_map = json.load(f)
    by_name = {d["name_persian"]: d for d in diseases}
    return diseases, by_name, alias_map


def load_existing_queries(paths: Sequence[Path]) -> Tuple[Set[str], List[Set[str]]]:
    """Load exact lookup keys and token sets for near-duplicate checks."""
    exact_keys: Set[str] = set()
    token_sets: List[Set[str]] = []
    for p in paths:
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        rows = data.get("Utterance", data if isinstance(data, list) else [])
        for row in rows:
            q = row.get("query", "")
            k = canonical_lookup_key(q)
            if k:
                exact_keys.add(k)
                token_sets.append(set(k.split()))
    return exact_keys, token_sets


def is_near_duplicate(
    query: str,
    exact_keys: Set[str],
    token_sets: List[Set[str]],
    jaccard_threshold: float = 0.78,
) -> bool:
    k = canonical_lookup_key(query)
    if not k or k in exact_keys:
        return True
    q_tokens = set(k.split())
    if len(q_tokens) < 4:
        return True
    for existing in token_sets:
        if not existing:
            continue
        inter = len(q_tokens & existing)
        if inter == 0:
            continue
        union = len(q_tokens | existing)
        if inter / union >= jaccard_threshold:
            return True
    return False


def compute_disease_deficits(
    diseases: List[Dict[str, Any]],
    existing_path: Path = CURATED_M3_PATH,
    target_min_per_disease: int = 20,
) -> Dict[str, int]:
    counts: collections.Counter[str] = collections.Counter()
    if existing_path.exists():
        with open(existing_path, "r", encoding="utf-8") as f:
            for row in json.load(f).get("Utterance", []):
                for d in row.get("diseases", []):
                    counts[d] += 1
    return {
        d["name_persian"]: max(1, target_min_per_disease - counts[d["name_persian"]])
        for d in diseases
    }


def _compatible_group(anchor: Dict[str, Any], candidate: Dict[str, Any]) -> bool:
    """Ensure paired diseases are demographically coherent."""
    a_sex, c_sex = anchor.get("sex_specificity", "all"), candidate.get("sex_specificity", "all")
    if a_sex != "all" and c_sex != "all" and a_sex != c_sex:
        return False
    a_age, c_age = anchor.get("age_group", "all"), candidate.get("age_group", "all")
    if a_age == "neonatal" and c_age not in ("neonatal", "pediatric", "all"):
        return False
    if c_age == "neonatal" and a_age not in ("neonatal", "pediatric", "all"):
        return False
    return True


def _symptom_similarity(d1: Dict[str, Any], d2: Dict[str, Any]) -> float:
    t1 = {tok for s in d1.get("symptoms", []) for tok in canonical_lookup_key(s).split() if len(tok) > 2}
    t2 = {tok for s in d2.get("symptoms", []) for tok in canonical_lookup_key(s).split() if len(tok) > 2}
    if not t1 or not t2:
        return 0.0
    return len(t1 & t2) / len(t1 | t2)


class ClinicalScenarioPlanner:
    """Plans balanced, demographically valid, clinically coherent generation specs."""

    def __init__(self, diseases: List[Dict[str, Any]], deficits: Dict[str, int], seed: int = 42):
        self.diseases = diseases
        self.deficits = deficits
        self.rng = random.Random(seed)

    def sample_target_diseases(self, k: int) -> List[Dict[str, Any]]:
        weights = [self.deficits.get(d["name_persian"], 1) for d in self.diseases]
        anchor = self.rng.choices(self.diseases, weights=weights, k=1)[0]
        if k == 1:
            return [anchor]

        # Score candidates by demographic compatibility + specialty / symptom overlap + deficit
        candidates = [d for d in self.diseases if d["name_persian"] != anchor["name_persian"] and _compatible_group(anchor, d)]
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for cand in candidates:
            sim = _symptom_similarity(anchor, cand)
            same_spec = 0.25 if cand["specialty"] == anchor["specialty"] else 0.0
            deficit_bonus = min(1.0, self.deficits.get(cand["name_persian"], 1) / 20.0) * 0.35
            jitter = self.rng.uniform(0.0, 0.15)
            scored.append((sim + same_spec + deficit_bonus + jitter, cand))
        scored.sort(key=lambda x: x[0], reverse=True)
        top_pool = [c for _, c in scored[: max(k * 4, 12)]]
        picked = self.rng.sample(top_pool, k=min(k - 1, len(top_pool)))
        return [anchor] + picked

    def pick_persona(self, group: List[Dict[str, Any]]) -> Dict[str, str]:
        ages = {d.get("age_group", "all") for d in group}
        if "neonatal" in ages or "pediatric" in ages:
            return next(p for p in PERSONAS if p["id"] == "parent_pediatric")
        if "adult" in ages:
            adult_personas = [p for p in PERSONAS if p["id"] != "parent_pediatric"]
            return self.rng.choice(adult_personas)
        return self.rng.choice(PERSONAS)

    def build_batch_spec(self, batch_size: int = 8) -> List[Dict[str, Any]]:
        specs: List[Dict[str, Any]] = []
        # Cardinality mix: 15% (1), 40% (2), 35% (3), 10% (4)
        card_choices = [1, 2, 3, 4]
        card_weights = [0.15, 0.40, 0.35, 0.10]
        for _ in range(batch_size):
            k = self.rng.choices(card_choices, weights=card_weights, k=1)[0]
            group = self.sample_target_diseases(k)
            persona = self.pick_persona(group)
            style = self.rng.choice(STYLES)
            scenario = "single_clear_case" if k == 1 else self.rng.choice(
                ["differential_diagnosis", "comorbidity_cooccurrence", "medication_and_symptom"]
            )
            specs.append({
                "target_diseases": group,
                "persona": persona,
                "style": style,
                "scenario_type": scenario,
            })
        return specs


def format_generation_prompt(specs: List[Dict[str, Any]]) -> str:
    """Build a strict, KB-grounded Persian prompt emphasizing clinical symptom-disease correspondence."""
    items_block: List[str] = []
    for idx, spec in enumerate(specs, start=1):
        d_summaries = []
        for d in spec["target_diseases"]:
            syms = "، ".join(d.get("symptoms", [])[:7])
            diag = "، ".join(d.get("diagnosis_methods", [])[:3])
            meds = "، ".join(d.get("medicines", [])[:3])
            cat = d.get("category", "")
            age_g = d.get("age_group", "all")
            sex_g = d.get("sex_specificity", "all")
            d_summaries.append(
                f"  - نام دقیق بیماری: \"{d['name_persian']}\" ({d['name_english']}) "
                f"[دسته: {cat} | سن: {age_g} | جنس: {sex_g}]\n"
                f"    علائم کلیدی: {syms}"
                + (f"\n    روش‌های تشخیصی/آزمایش: {diag}" if diag else "")
                + (f"\n    داروهای مرتبط: {meds}" if meds else "")
            )
        items_block.append(
            f"مورد {idx}:\n"
            f"  نوع سناریو: {spec['scenario_type']}\n"
            f"  شخصیت بیمار: {spec['persona']['label']}\n"
            f"  لحن نگارش: {spec['style']}\n"
            f"  بیماری‌های هدف (فقط از همین نام‌های دقیق استفاده شود):\n" + "\n".join(d_summaries)
        )

    prompt = (
        "شما یک پزشک متخصص و طراح دیتاست‌های بالینی استاندارد به زبان فارسی هستید.\n"
        f"بر اساس {len(specs)} سناریوی زیر، برای هر مورد دقیقاً یک شرح حال/پرسش طبیعی و دقیق از زبان بیمار (یا والدین کودک) تولید کنید.\n\n"
        "قوانین بالینی و پژوهشی الزامی:\n"
        "1. **تطابق دقیق علائم با بیماری (Symptom-Disease Correspondence):** در متن پرسش، برای *تک‌تک* بیماری‌های هدف، علائم افتراقی یا نشانه‌های مشخص آن بیماری (همراه با سرنخ زمانی مثل حاد/مزمن، تشدید شبانه، ارتباط با غذا یا فعالیت) به صورت طبیعی و منسجم گنجانده شود تا هر بیماری واقعاً از نظر پزشکی قابل استنتاج باشد.\n"
        "2. **پرهیز از چسباندن مصنوعی:** از عبارات کلیشه‌ای مثل «در کنارش... به علاوه...» پرهیز کنید؛ علائم را در قالب یک روایت واحد بالینی (تشخیص افتراقی، هم‌ابتلایی واقعی یا عارضه دارویی) بیان کنید.\n"
        "3. **حفظ انسجام جمعیتی:** سن، جنس و زمینه بیمار در متن با بیماری‌های هدف همخوان باشد (مثلاً برای بیماری‌های نوزادی از زبان والدین).\n"
        "4. **عدم افشای نام بیماری (ممنوعیت مطلق):** هرگز نام فارسی یا انگلیسی بیماری‌های هدف را در متن پرسش بیمار ننویسید (حتی به صورت حدس و گمان مثل «نگرانم نکنه فلان بیماری باشه»). در سناریوی medication_and_symptom فقط نام دارو یا علائم جدید را بنویسید، نه نام بیماری را.\n"
        "5. **پایبندی مطلق به واژگان مرجع:** در فیلد \"diseases\" دقیقاً همان رشته \"نام دقیق بیماری\" داده‌شده را بدون هیچ تغییر املایی قرار دهید.\n"
        "6. **شواهد بالینی:** در فیلد \"clinical_evidence\" یک نگاشت کوتاه از هر بیماری به علائم ذکرشده در متن ارائه دهید.\n"
        "7. خروجی را صرفاً به صورت یک JSON معتبر با ساختار زیر برگردانید (بدون هیچ متن اضافه‌ای خارج از JSON):\n\n"
        "{\n"
        '  "Utterance": [\n'
        "    {\n"
        '      "query": "متن طبیعی شرح حال بیمار به فارسی...",\n'
        '      "diseases": ["نام دقیق بیماری ۱", "نام دقیق بیماری ۲"],\n'
        '      "clinical_evidence": {"نام دقیق بیماری ۱": ["علائم ذکرشده در متن"], "نام دقیق بیماری ۲": ["علائم ذکرشده در متن"]},\n'
        '      "scenario_type": "differential_diagnosis"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "سناریوها:\n" + "\n\n".join(items_block)
    )
    return prompt


def extract_json_payload(raw_text: str) -> Optional[Dict[str, Any]]:
    """Extract JSON object from LLM output, stripping markdown code fences if present."""
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def validate_and_filter_batch(
    raw_items: List[Dict[str, Any]],
    by_name: Dict[str, Dict[str, Any]],
    alias_map: Dict[str, str],
    exact_keys: Set[str],
    token_sets: List[Set[str]],
    backend_tag: str,
    model_name: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """Validate schema, KB grounding, demographic coherence, and deduplication."""
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, str]] = []

    for item in raw_items:
        if not isinstance(item, dict):
            rejected.append({"reason": "not_a_dict", "item": str(item)[:120]})
            continue
        query = normalize_persian_text(item.get("query", ""))
        raw_diseases = item.get("diseases", [])
        if not query or len(query) < 20 or not isinstance(raw_diseases, list) or not raw_diseases:
            rejected.append({"reason": "empty_or_short_query", "query": query[:80]})
            continue

        # Canonicalize labels against closed KB vocabulary
        canon_diseases: List[str] = []
        unmapped: List[str] = []
        for d in raw_diseases:
            canon = alias_map.get(canonical_lookup_key(str(d)))
            if canon and canon in by_name:
                if canon not in canon_diseases:
                    canon_diseases.append(canon)
            else:
                unmapped.append(str(d))

        if unmapped or not (1 <= len(canon_diseases) <= 4):
            rejected.append({"reason": f"oov_or_invalid_cardinality:{unmapped}", "query": query[:80]})
            continue

        # Check demographic coherence across predicted diseases
        sexes = {by_name[d].get("sex_specificity", "all") for d in canon_diseases}
        if "male" in sexes and "female" in sexes:
            rejected.append({"reason": "sex_conflict", "query": query[:80]})
            continue

        # Reject if any target disease name or short alias leaks verbatim into the query
        q_norm_cmp = canonical_lookup_key(query)
        leaked_names = []
        for d in canon_diseases:
            candidates = [d, d.split("(")[0].strip()] + by_name[d].get("aliases_persian", [])
            for cand in candidates:
                ck = canonical_lookup_key(cand)
                if len(ck) >= 4 and ck in q_norm_cmp:
                    leaked_names.append(cand)
                    break
        if leaked_names:
            rejected.append({"reason": f"disease_name_leaked:{leaked_names}", "query": query[:80]})
            continue

        # Deduplication gate
        if is_near_duplicate(query, exact_keys, token_sets):
            rejected.append({"reason": "duplicate_or_near_duplicate", "query": query[:80]})
            continue

        qk = canonical_lookup_key(query)
        exact_keys.add(qk)
        token_sets.append(set(qk.split()))

        accepted_row = {
            "query": query,
            "diseases": canon_diseases,
            "disease_ids": [by_name[d]["disease_id"] for d in canon_diseases],
            "specialties": sorted({by_name[d]["specialty"] for d in canon_diseases}),
            "num_diseases": len(canon_diseases),
            "scenario_type": item.get("scenario_type", "differential_diagnosis"),
            "source": backend_tag,
            "generator_model": model_name,
        }
        ce = item.get("clinical_evidence")
        if isinstance(ce, dict) and ce:
            # Ensure every target disease has at least 1 grounded symptom in clinical_evidence
            missing_ev = [
                d for d in canon_diseases
                if not isinstance(ce.get(d), list) or len(ce.get(d)) == 0
            ]
            if missing_ev:
                rejected.append({"reason": f"missing_clinical_evidence:{missing_ev}", "query": query[:80]})
                continue
            accepted_row["clinical_evidence"] = ce
        accepted.append(accepted_row)

    return accepted, rejected
