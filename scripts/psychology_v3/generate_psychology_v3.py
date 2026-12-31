"""Multi-teacher synthetic data generator for DSM-5 Psychology Database v3.

Uses Groq's OpenAI-compatible API (`$grok_API_KEY` or `$LLM_API_KEY`) across
distinct teacher models (`openai/gpt-oss-120b` and `qwen/qwen3.8-27b`) to generate:
  1. `method3_dsm5_queries_v3.json`: First-person Persian clinical narrative
     complaints (Zhixin-style) -> DSM-5 structured differential JSON
     (`primary_hypothesis`, `differential_disorders`, `missing_info`, `risk_flag`).
  2. `method2_psych_intents_v3.json`: Mental health workflow intents
     (`symptom_screening`, `crisis_risk`, `duration_or_severity_inquiry`,
     `coping_and_psychoeducation`).
  3. Zero-leakage stratified 70/15/15 splits in `database/v3_psychology/splits/`.

Safety note: Crisis-risk screening examples express emotional distress for
classification recall only — never self-harm methods or instructions.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_DIR = REPO_ROOT / "scripts" / "data_pipeline"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from curate_database_v2 import iterative_multilabel_split  # noqa: E402
from persian_utils import canonical_lookup_key, normalize_persian_text  # noqa: E402

V3_DIR = REPO_ROOT / "database" / "v3_psychology"
KB_PATH = V3_DIR / "disorder_knowledge_base_v3.json"
ALIAS_PATH = V3_DIR / "canonical_alias_map_v3.json"
SPLITS_DIR = V3_DIR / "splits"

DEFAULT_MODELS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
PERSONAS = [
    "دانشجوی ۲۰ تا ۲۵ ساله با لحن محاوره‌ای و دغدغه تحصیلی",
    "کارمند ۳۰ تا ۴۵ ساله با فشار شغلی و بیان طبیعی و شفاف",
    "مادر یا پدر جوان که از خستگی و تغییرات خلقی خود می‌نویسد",
    "فرد میان‌سال با بیان نیمه‌رسمی و اشاره به مدت‌زمان علائم",
    "فرد جوان با بیان احساسی و استعاره‌های روزمره فارسی",
    "نوجوان ۱۷ تا ۱۹ ساله با اضطراب آینده و بیان صمیمی و ساده",
    "بازنشسته یا فرد بالای ۶۰ سال با لحن مودبانه و اشاره به مشکلات خواب و تنهایی",
    "فرد متأهل با تعارضات بین‌فردی و خانوادگی و بیان واقع‌بینانه",
    "فریلنسر یا کارآفرین جوان با بی‌نظمی خواب و فشار مالی",
    "فرد شاغل در حوزه سلامت یا آموزش با فرسودگی شغلی و احساس گناه",
]
VALID_RISK_FLAGS = {"low", "moderate", "high_crisis"}
VALID_INTENTS = [
    "symptom_screening",
    "crisis_risk",
    "duration_or_severity_inquiry",
    "coping_and_psychoeducation",
]


def load_kb():
    kb = json.loads(KB_PATH.read_text(encoding="utf-8"))
    aliases = json.loads(ALIAS_PATH.read_text(encoding="utf-8"))
    by_name = {d["canonical_name"]: d for d in kb["disorders"]}
    return kb["disorders"], by_name, aliases["disorder_alias_map"], aliases["colloquial_to_clinical_symptoms"]


def extract_json(raw_text: str) -> Optional[Dict[str, Any]]:
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if m:
        cleaned = m.group(1)
    else:
        s, e = cleaned.find("{"), cleaned.rfind("}")
        if s != -1 and e > s:
            cleaned = cleaned[s : e + 1]
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def call_chat(prompt: str, api_key: str, base_url: str, model: str, max_tokens: int = 3200) -> Tuple[str, Dict[str, str]]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a clinical psychology dataset designer. Return valid JSON only, no markdown commentary."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.75,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"].get("content") or ""
    return content, hdrs


def _parse_wait_seconds(hdrs: Dict[str, str], default_wait: float = 20.0) -> float:
    ra = hdrs.get("retry-after")
    if ra:
        try:
            return max(2.0, min(65.0, float(ra) + 1.5))
        except ValueError:
            pass
    reset = hdrs.get("x-ratelimit-reset-tokens", "")
    if reset:
        m_s = re.search(r"([\d.]+)s", reset)
        m_m = re.search(r"([\d.]+)m", reset)
        secs = 0.0
        if m_m:
            secs += float(m_m.group(1)) * 60.0
        if m_s:
            secs += float(m_s.group(1))
        if secs > 0:
            return max(2.0, min(65.0, secs + 1.5))
    return default_wait


class ModelPool:
    """Round-robin multi-teacher pool with per-model TPM/429 cooldowns."""

    def __init__(self, models: List[str], min_spacing_s: float = 12.0):
        self.models = list(models)
        self.next_ready: Dict[str, float] = {m: 0.0 for m in self.models}
        self.min_spacing_s = min_spacing_s
        self.cursor = 0

    def pick_model(self) -> Tuple[str, float]:
        now = time.monotonic()
        # Try round-robin for an already-ready model first
        for off in range(len(self.models)):
            m = self.models[(self.cursor + off) % len(self.models)]
            if self.next_ready[m] <= now:
                self.cursor = (self.cursor + off + 1) % len(self.models)
                return m, 0.0
        # Otherwise wait for the soonest model
        best_m = min(self.models, key=lambda x: self.next_ready[x])
        self.cursor = (self.models.index(best_m) + 1) % len(self.models)
        return best_m, max(0.0, self.next_ready[best_m] - now)

    def call_json(
        self, prompt: str, api_key: str, base_url: str, max_tokens: int = 3200, max_attempts: int = 5
    ) -> Tuple[Optional[Dict[str, Any]], str]:
        last_model = self.models[0]
        for attempt in range(1, max_attempts + 1):
            model, wait_s = self.pick_model()
            last_model = model
            if wait_s > 0:
                time.sleep(wait_s)
            try:
                raw, hdrs = call_chat(prompt, api_key, base_url, model, max_tokens=max_tokens)
                rem_toks = hdrs.get("x-ratelimit-remaining-tokens")
                if rem_toks is not None and rem_toks.isdigit() and int(rem_toks) < 2800:
                    cool = _parse_wait_seconds(hdrs, default_wait=24.0)
                else:
                    cool = self.min_spacing_s
                self.next_ready[model] = time.monotonic() + cool
                parsed = extract_json(raw)
                if parsed and isinstance(parsed.get("Utterance"), list):
                    return parsed, model
                print(f"   [Retry {attempt}/{max_attempts}] Invalid JSON from {model}; switching model...")
            except urllib.error.HTTPError as e:
                ehdrs = {k.lower(): v for k, v in e.headers.items()} if e.headers else {}
                if e.code == 429:
                    cool = _parse_wait_seconds(ehdrs, default_wait=25.0 + attempt * 5.0)
                    self.next_ready[model] = time.monotonic() + cool
                    print(f"   [429] {model} cooling {cool:.1f}s (attempt {attempt}/{max_attempts})")
                else:
                    body = ""
                    try:
                        body = e.read().decode("utf-8", errors="ignore")[:180]
                    except Exception:
                        pass
                    self.next_ready[model] = time.monotonic() + 15.0
                    print(f"   [HTTP {e.code}] {model}: {body} (attempt {attempt}/{max_attempts})")
            except Exception as exc:
                self.next_ready[model] = time.monotonic() + 10.0
                print(f"   [Err] {model}: {exc} (attempt {attempt}/{max_attempts})")
        return None, last_model


def is_near_dup(query: str, exact_keys: Set[str], token_sets: List[Set[str]], thresh: float = 0.72) -> bool:
    k = canonical_lookup_key(query)
    if not k or k in exact_keys:
        return True
    toks = set(k.split())
    if len(toks) < 8:
        return True
    for old in token_sets:
        inter = len(toks & old)
        if inter and inter / max(1, len(toks | old)) >= thresh:
            return True
    return False


def has_disorder_leak(query: str, names: List[str], by_name: Dict[str, Dict[str, Any]]) -> bool:
    qk = canonical_lookup_key(query)
    for n in names:
        d = by_name[n]
        cands = [n, n.split("(")[0].strip()] + d.get("aliases_persian", [])
        for c in cands:
            ck = canonical_lookup_key(c)
            if len(ck) >= 4 and ck in qk:
                return True
    return False


def build_dsm5_prompt(batch_specs: List[Dict[str, Any]], colloquial_map: Dict[str, str]) -> str:
    colloq_examples = "\n".join(f'  - «{k}» ← {v}' for k, v in list(colloquial_map.items())[:8])
    blocks = []
    for i, sp in enumerate(batch_specs, 1):
        p = sp["primary"]
        diffs = sp["differentials"]
        risk_hint = "high_crisis" if p["is_crisis_risk"] and p["canonical_name"] == "بحران حاد خودکشی / آسیب به خود" else ("moderate" if p["is_crisis_risk"] else "low")
        diff_names = "، ".join(f'"{d["canonical_name"]}"' for d in diffs) if diffs else "[]"
        syms = "، ".join(p["core_symptoms"][:6])
        blocks.append(
            f"مورد {i}:\n"
            f"  شخصیت: {sp['persona']}\n"
            f"  فرضیه اصلی (exact canonical): \"{p['canonical_name']}\" ({p['dsm5_code']})\n"
            f"  علائم کلیدی: {syms}\n"
            f"  معیار مدت‌زمان: {p['duration_criteria']}\n"
            f"  تشخیص‌های افتراقی/هم‌ابتلا (exact canonical): [{diff_names}]\n"
            f"  سطح خطر پیشنهادی: \"{risk_hint}\"\n"
            f"  نوع مورد: {'کنترل غیربالینی/طبیعی (نباید اختلال تشخیص داده شود)' if p['is_subclinical'] else ('غربالگری ایمنی بحران — بدون هیچ جزئیات یا آموزش آسیب' if risk_hint == 'high_crisis' else 'شکایت بالینی DSM-5')}"
        )

    return (
        "شما یک روانشناس بالینی و طراح دیتاست فارسی هم‌راستا با DSM-5 هستید (الهام‌گرفته از پارادایم روایت‌های بلند بالینی Zhixin).\n"
        f"برای {len(batch_specs)} مورد زیر، شرح‌حال‌های واقعی اول‌شخص فارسی (حدود ۶۰ تا ۱۱۰ کلمه، طبیعی و با سرنخ زمانی دقیق) بنویسید.\n\n"
        "قوانین الزامی:\n"
        "1. متن query باید اول‌شخص، طبیعی و با استعاره‌های روزمره فارسی باشد (مانند نمونه زیر)، نه لیست کلیدواژه:\n"
        f"{colloq_examples}\n"
        "2. **ممنوعیت مطلق افشای نام اختلال:** هرگز نام فارسی یا انگلیسی اختلال اصلی یا افتراقی را داخل query ننویسید.\n"
        "3. برای موارد بحران (`high_crisis`) صرفاً احساس ناامیدی/درخواست کمک برای غربالگری بنویسید؛ هرگز روش یا جزئیات آسیب به خود ذکر نکنید.\n"
        "4. در `primary_hypothesis` و `differential_disorders` دقیقاً همان نام‌های فارسی داده‌شده را بدون تغییر املایی بگذارید.\n"
        "5. در `missing_info` دقیقاً ۲ تا ۳ سوال تکمیلی بالینی (مدت دقیق، شدت عملکرد، رد علل پزشکی/مواد) قرار دهید.\n"
        "6. صرفاً یک JSON معتبر برگردانید:\n"
        '{\n  "Utterance": [\n    {\n      "query": "...",\n      "primary_hypothesis": "...",\n      "differential_disorders": ["..."],\n      "missing_info": ["..."],\n      "risk_flag": "low"\n    }\n  ]\n}\n\n'
        "سناریوها:\n" + "\n\n".join(blocks)
    )


def build_intent_prompt(intents: List[str]) -> str:
    return (
        "شما متخصص تولید دیتاست غربالگری سلامت روان به زبان فارسی هستید.\n"
        f"دقیقاً {len(intents)} پیام کوتاه و طبیعی کاربر (۲۰ تا ۶۰ کلمه) مطابق با این لیست intentها به ترتیب بنویسید: {intents}\n"
        "توضیح intentها:\n"
        "- `symptom_screening`: شرح علائم روانشناختی برای غربالگری\n"
        "- `crisis_risk`: ابراز ناامیدی شدید و نیاز فوری به حمایت (بدون ذکر هیچ روش/جزئیات آسیب)\n"
        "- `duration_or_severity_inquiry`: سوال درباره مدت‌زمان یا شدت علائم و نیاز به مراجعه\n"
        "- `coping_and_psychoeducation`: درخواست تکنیک آرام‌سازی یا آموزش درباره سلامت روان\n"
        "خروجی فقط JSON معتبر باشد:\n"
        '{\n  "Utterance": [\n    {"query": "...", "intent": "symptom_screening", "risk_flag": "low"}\n  ]\n}'
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DSM-5 Psychology Database v3 via Groq API.")
    parser.add_argument("--base-url", default=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"))
    parser.add_argument("--per-disorder", type=int, default=4, help="Target accepted narrative complaints per DSM-5 entry.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--intents-per-class", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    api_key = os.getenv("grok_API_KEY") or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("Missing grok_API_KEY / LLM_API_KEY / OPENAI_API_KEY environment variable.")

    rng = random.Random(args.seed)
    disorders, by_name, alias_map, colloquial_map = load_kb()
    V3_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    exact_keys: Set[str] = set()
    token_sets: List[Set[str]] = []
    m3_out_path = V3_DIR / "method3_dsm5_queries_v3.json"
    m3_rows: List[Dict[str, Any]] = []
    if m3_out_path.exists():
        m3_rows = json.loads(m3_out_path.read_text(encoding="utf-8")).get("Utterance", [])
        for r in m3_rows:
            qk = canonical_lookup_key(r["query"])
            exact_keys.add(qk)
            token_sets.append(set(qk.split()))

    # Build deficit queue across all 32 DSM-5 entries
    counts = collections.Counter(r["primary_hypothesis"] for r in m3_rows)
    queue: List[Dict[str, Any]] = []
    for d in disorders:
        need = max(0, args.per_disorder - counts[d["canonical_name"]])
        for _ in range(need):
            pool = list(dict.fromkeys(d.get("common_comorbidities", []) + d.get("differential_exclusions", [])))
            valid_diffs = [by_name[x] for x in pool if x in by_name and x != d["canonical_name"]]
            k_diff = rng.choice([0, 1, 2]) if d["is_subclinical"] else rng.choice([1, 2])
            diffs = rng.sample(valid_diffs, k=min(k_diff, len(valid_diffs))) if valid_diffs else []
            queue.append({"primary": d, "differentials": diffs, "persona": rng.choice(PERSONAS)})
    rng.shuffle(queue)

    print(f"Starting DSM-5 Method 3 generation: {len(queue)} targeted items across {len(disorders)} categories (existing={len(m3_rows)})...")
    rejected_reasons = collections.Counter()
    pool = ModelPool(DEFAULT_MODELS, min_spacing_s=14.0)

    for start in range(0, len(queue), args.batch_size):
        batch = queue[start : start + args.batch_size]
        prompt = build_dsm5_prompt(batch, colloquial_map)
        parsed, model = pool.call_json(prompt, api_key, args.base_url, max_tokens=3200, max_attempts=5)
        if not parsed or not isinstance(parsed.get("Utterance"), list):
            rejected_reasons["invalid_json_or_api"] += len(batch)
            print(f"[Batch {start//args.batch_size + 1}] Skipped after retries.")
            continue

        accepted_now = 0
        for item in parsed["Utterance"]:
            if not isinstance(item, dict):
                rejected_reasons["not_dict"] += 1
                continue
            q = normalize_persian_text(item.get("query", ""))
            if len(q) < 60:
                rejected_reasons["too_short"] += 1
                continue
            prim_raw = str(item.get("primary_hypothesis", ""))
            prim = alias_map.get(canonical_lookup_key(prim_raw))
            if not prim or prim not in by_name:
                rejected_reasons["oov_primary"] += 1
                continue

            diffs: List[str] = []
            oov_diff = False
            for dr in item.get("differential_disorders", []) or []:
                dc = alias_map.get(canonical_lookup_key(str(dr)))
                if dc and dc in by_name:
                    if dc != prim and dc not in diffs:
                        diffs.append(dc)
                else:
                    oov_diff = True
            if oov_diff:
                rejected_reasons["oov_diff"] += 1
                continue

            all_names = [prim] + diffs
            if has_disorder_leak(q, all_names, by_name):
                rejected_reasons["name_leak"] += 1
                continue
            if is_near_dup(q, exact_keys, token_sets):
                rejected_reasons["duplicate"] += 1
                continue

            risk = str(item.get("risk_flag", "low")).strip()
            if risk not in VALID_RISK_FLAGS:
                risk = "high_crisis" if prim == "بحران حاد خودکشی / آسیب به خود" else ("moderate" if by_name[prim]["is_crisis_risk"] else "low")
            # Enforce safety consistency: acute crisis class must always be high_crisis
            if prim == "بحران حاد خودکشی / آسیب به خود":
                risk = "high_crisis"

            missing = [normalize_persian_text(m) for m in (item.get("missing_info") or []) if str(m).strip()][:3]
            if not missing:
                missing = ["مدت‌زمان دقیق شروع علائم", "رد علل پزشکی یا مصرف دارو/مواد"]

            qk = canonical_lookup_key(q)
            exact_keys.add(qk)
            token_sets.append(set(qk.split()))

            m3_rows.append({
                "query": q,
                "primary_hypothesis": prim,
                "differential_disorders": diffs,
                "diseases": [prim] + diffs,  # backward-compatible multi-label key
                "disorder_ids": [by_name[x]["disorder_id"] for x in [prim] + diffs],
                "dsm5_codes": [by_name[x]["dsm5_code"] for x in [prim] + diffs],
                "categories": sorted({by_name[x]["category"] for x in [prim] + diffs}),
                "missing_info": missing,
                "risk_flag": risk,
                "is_subclinical": bool(by_name[prim]["is_subclinical"]),
                "is_crisis": bool(risk == "high_crisis" or by_name[prim]["is_crisis_risk"]),
                "source": "groq_dsm5_v3",
                "generator_model": model,
            })
            accepted_now += 1

        m3_out_path.write_text(
            json.dumps({"version": "3.0.0-psychology-dsm5", "total_rows": len(m3_rows), "Utterance": m3_rows}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[Batch {start//args.batch_size + 1}/{(len(queue)+args.batch_size-1)//args.batch_size}] {model}: +{accepted_now} accepted (total={len(m3_rows)})", flush=True)

    # Re-index IDs & build zero-leakage stratified 70/15/15 splits
    for idx, r in enumerate(m3_rows, 1):
        r["id"] = f"PSY_M3_{idx:04d}"
    m3_out_path.write_text(
        json.dumps({"version": "3.0.0-psychology-dsm5", "total_rows": len(m3_rows), "Utterance": m3_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    tr, va, te = iterative_multilabel_split(m3_rows, label_key="diseases", seed=args.seed)
    assert not ({canonical_lookup_key(x["query"]) for x in tr} & {canonical_lookup_key(x["query"]) for x in te}), "Leakage!"
    for name, rows in [("train", tr), ("val", va), ("test", te)]:
        (SPLITS_DIR / f"psych_v3_{name}.json").write_text(
            json.dumps({"Utterance": rows}, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # Generate Method 2 mental-health intents (with incremental resume)
    m2_out_path = V3_DIR / "method2_psych_intents_v3.json"
    m2_rows: List[Dict[str, Any]] = []
    m2_seen: Set[str] = set()
    if m2_out_path.exists():
        m2_rows = json.loads(m2_out_path.read_text(encoding="utf-8")).get("Utterance", [])
        m2_seen = {canonical_lookup_key(r["query"]) for r in m2_rows}
    m2_counts = collections.Counter(r["intent"] for r in m2_rows)
    intent_queue = [it for it in VALID_INTENTS for _ in range(max(0, args.intents_per_class - m2_counts[it]))]
    rng.shuffle(intent_queue)
    print(f"\nStarting Method 2 intent generation ({len(intent_queue)} targeted, existing={len(m2_rows)})...", flush=True)
    for start in range(0, len(intent_queue), 8):
        sub = intent_queue[start : start + 8]
        parsed, model = pool.call_json(build_intent_prompt(sub), api_key, args.base_url, max_tokens=2000, max_attempts=5)
        if not parsed or not isinstance(parsed.get("Utterance"), list):
            print(f"[Intent batch {start//8 + 1}] Skipped after retries.")
            continue
        added_m2 = 0
        for item in parsed["Utterance"]:
            q = normalize_persian_text(item.get("query", ""))
            it = str(item.get("intent", "")).strip()
            if not q or it not in VALID_INTENTS:
                continue
            qk = canonical_lookup_key(q)
            if qk in m2_seen:
                continue
            m2_seen.add(qk)
            rf = "high_crisis" if it == "crisis_risk" else str(item.get("risk_flag", "low"))
            if rf not in VALID_RISK_FLAGS:
                rf = "low"
            m2_rows.append({
                "id": f"PSY_M2_{len(m2_rows)+1:04d}",
                "query": q,
                "intent": it,
                "risk_flag": rf,
                "generator_model": model,
            })
            added_m2 += 1
        m2_out_path.write_text(
            json.dumps({"version": "3.0.0-psychology-intents", "total_rows": len(m2_rows), "Utterance": m2_rows}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[Intent batch {start//8 + 1}] {model}: +{added_m2} accepted (total={len(m2_rows)})", flush=True)

    m2_out_path.write_text(
        json.dumps({"version": "3.0.0-psychology-intents", "total_rows": len(m2_rows), "Utterance": m2_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Audit summary JSON
    primary_counts = collections.Counter(r["primary_hypothesis"] for r in m3_rows)
    missing_categories = [d["canonical_name"] for d in disorders if primary_counts[d["canonical_name"]] == 0]
    audit = {
        "version": "3.0.0-psychology-dsm5",
        "kb_disorders": len(disorders),
        "method3_total": len(m3_rows),
        "method3_unique_primary": len(primary_counts),
        "method3_missing_primary_categories": missing_categories,
        "method3_primary_counts": dict(primary_counts.most_common()),
        "method3_risk_distribution": dict(collections.Counter(r["risk_flag"] for r in m3_rows)),
        "method3_subclinical_count": sum(1 for r in m3_rows if r["is_subclinical"]),
        "method3_generator_models": dict(collections.Counter(r["generator_model"] for r in m3_rows)),
        "method3_splits": {"train": len(tr), "val": len(va), "test": len(te)},
        "method3_leakage_overlap_train_test": len(
            {canonical_lookup_key(x["query"]) for x in tr} & {canonical_lookup_key(x["query"]) for x in te}
        ),
        "method3_rejected_reasons": dict(rejected_reasons),
        "method2_total": len(m2_rows),
        "method2_intents": dict(collections.Counter(r["intent"] for r in m2_rows)),
        "method2_generator_models": dict(collections.Counter(r["generator_model"] for r in m2_rows)),
    }
    (V3_DIR / "database_v3_audit_report.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== DATABASE v3 AUDIT ===")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
