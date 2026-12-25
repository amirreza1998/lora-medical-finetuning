"""Shared Persian text normalization and disease-name canonicalization utilities."""

from __future__ import annotations

import re
from typing import Dict, Iterable, List

# Arabic -> Persian character normalization map
_CHAR_MAP = str.maketrans({
    "ي": "ی",
    "ى": "ی",
    "ك": "ک",
    "ۀ": "ه",
    "ة": "ه",
    "ؤ": "و",
    "إ": "ا",
    "أ": "ا",
    "ٱ": "ا",
    "٠": "0",
    "١": "1",
    "٢": "2",
    "٣": "3",
    "٤": "4",
    "٥": "5",
    "٦": "6",
    "٧": "7",
    "٨": "8",
    "٩": "9",
    "۰": "0",
    "۱": "1",
    "۲": "2",
    "۳": "3",
    "۴": "4",
    "۵": "5",
    "۶": "6",
    "۷": "7",
    "۸": "8",
    "۹": "9",
})

# Arabic diacritics & tatweel
_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_WHITESPACE_RE = re.compile(r"\s+")
_ZWNJ = "\u200c"

# Known corrupted mixed-script substrings produced during v1 LLM generation
_CORRUPTION_FIXES = {
    "تIROئید": "تیروئید",
    "تiroئید": "تیروئید",
    "توبرگوز مغزی": "سل",
    "تست تودرکولین": "تست توبرکولین",
    "تب و تابوت": "سل",
}


def normalize_persian_text(text: str, keep_zwnj: bool = True) -> str:
    """Normalize Persian/Arabic variants, digits, diacritics, and whitespace."""
    if not text or not isinstance(text, str):
        return ""
    cleaned = text.translate(_CHAR_MAP)
    cleaned = _DIACRITICS_RE.sub("", cleaned)
    for bad, good in _CORRUPTION_FIXES.items():
        cleaned = cleaned.replace(bad, good)
    if not keep_zwnj:
        cleaned = cleaned.replace(_ZWNJ, " ")
    else:
        # Collapse multiple ZWNJs and strip ZWNJ next to spaces
        cleaned = re.sub(r"\u200c+", _ZWNJ, cleaned)
        cleaned = re.sub(r"\s*\u200c\s*", lambda m: " " if " " in m.group(0) else _ZWNJ, cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def canonical_lookup_key(text: str) -> str:
    """Produce a strict comparison key ignoring ZWNJ, punctuation, and case."""
    norm = normalize_persian_text(text, keep_zwnj=False).lower()
    norm = re.sub(r"[\(\)\[\]\"'`.,،؛:!\?؟\-–—/]", " ", norm)
    norm = _WHITESPACE_RE.sub(" ", norm).strip()
    return norm


def deduplicate_persian_list(items: Iterable[str]) -> List[str]:
    """Deduplicate a list of Persian phrases preserving order and richest form."""
    seen: Dict[str, str] = {}
    order: List[str] = []
    for raw in items:
        if not raw or not isinstance(raw, str):
            continue
        cleaned = normalize_persian_text(raw)
        if not cleaned:
            continue
        key = canonical_lookup_key(cleaned)
        if not key:
            continue
        if key not in seen:
            seen[key] = cleaned
            order.append(key)
    return [seen[k] for k in order]
