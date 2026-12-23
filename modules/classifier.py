"""
classifier.py — Hybrid multilingual document classification engine.

Three modes supported:

1. "hybrid"   (default, 100% offline, instant)
   Combines:
   - Upgraded specificity-weighted keyword scorer with:
     * Unicode NFC normalization + Indic nukta/ZWNJ/ZWJ stripping
     * Indic word-start boundary matching (prevents short words like
       Kannada 'ಮತ' from matching inside 'ಮತ್ತು', or 'ಸಾಲ' inside 'ಮಸಾಲೆ')
     * Lightweight English stemming / plural normalization
     * Sublinear term frequency (1 + log(count)) + phrase boost (2.5x)
     * Cross-category specificity (IDF-style) weighting
     * Code-mixed document support (Indic + English)
   - Trained scikit-learn TF-IDF (word + char_wb) soft-voting ensemble
     (LogisticRegression + ComplementNB) loaded from data/model.joblib.

2. "keyword"  (100% offline, instant, no ML model required)
   Uses only the upgraded keyword scorer above.

3. "zero-shot" (optional, requires transformers/torch + internet)
   Translates non-English text to English and runs a pretrained NLI model.
   Falls back to hybrid mode if unavailable.

Documents in unsupported languages (outside the 6 supported languages)
or with balanced multi-field signals are routed to "General Files".

All modes return:
    {
        "category": "technology",
        "confidence": 0.83,
        "scores": {"technology": 0.83, "business": 0.10, ...},
        "language": "hi",
        "mode_used": "hybrid" | "keyword" | "zero-shot",
        "is_multi_field": True | False,
    }
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache

from config import BASE_DIR, CATEGORIES, KEYWORDS_PATH
from modules.language import detect_language, is_supported_language
from modules.translate import translate_to_english

_TOPIC_CATEGORY_KEYS = [c for c in CATEGORIES.keys() if c != "general"]
_MODEL_PATH = BASE_DIR / "data" / "model.joblib"

_MULTI_FIELD_RATIO = 0.70
_MIN_KEYWORD_SCORE = 0.9

# Indic script range + virama/halant characters (Devanagari, Tamil, Telugu, Kannada, Malayalam)
_INDIC_CHAR_CLASS = r"[\u0900-\u0D7F]"
_VIRAMA_CLASS = r"[\u094d\u0bcd\u0c4d\u0ccd\u0d4d]"


def _normalize_text(text: str) -> str:
    """Unicode NFC + strip Indic nukta/ZWNJ/ZWJ so variant spellings match."""
    text = unicodedata.normalize("NFC", text or "")
    return text.replace("\u093c", "").replace("\u200c", "").replace("\u200d", "")


def _stem_en(word: str) -> str:
    """Lightweight plural-only normalizer (avoids conflating gerund nouns
    like 'bowling'/'fielding'/'earnings' with 'bowl'/'field'/'earn')."""
    w = word.lower()
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "sses", "xes", "zes")) and len(w) > 5:
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is", "as")):
        return w[:-1]
    return w


def _make_general_result(lang: str, mode_used: str, is_multi_field: bool = False) -> dict:
    scores = {cat: 0.0 for cat in _TOPIC_CATEGORY_KEYS}
    scores["general"] = 1.0
    return {
        "category": "general",
        "confidence": 0.0,
        "scores": scores,
        "language": lang,
        "mode_used": mode_used,
        "is_multi_field": is_multi_field,
    }


# ── Cached keyword data + compiled patterns + specificity weights ──
_keywords_cache: dict | None = None
_keywords_mtime: float = 0.0
_compiled_cache: dict = {}
_specificity_cache: dict = {}


def _load_keywords() -> dict:
    """Load (and cache) keywords JSON, auto-reloading when modified on disk."""
    global _keywords_cache, _keywords_mtime, _compiled_cache, _specificity_cache
    try:
        mtime = KEYWORDS_PATH.stat().st_mtime
    except OSError:
        mtime = 0.0
    if _keywords_cache is None or mtime != _keywords_mtime:
        with open(KEYWORDS_PATH, encoding="utf-8-sig") as f:
            raw_kw = json.load(f)
        _keywords_cache = raw_kw
        _keywords_mtime = mtime
        _compiled_cache = {}
        _specificity_cache = {}
        _build_keyword_index(raw_kw)
    return _keywords_cache


def _build_keyword_index(raw_kw: dict) -> None:
    for lang, cat_map in raw_kw.items():
        cat_membership: dict[str, set[str]] = defaultdict(set)
        for cat in _TOPIC_CATEGORY_KEYS:
            for w in cat_map.get(cat, []):
                norm_w = _normalize_text(w).strip().lower()
                if norm_w:
                    cat_membership[norm_w].add(cat)
        _specificity_cache[lang] = {
            w: 1.0 / len(cats) for w, cats in cat_membership.items()
        }

        lang_entries: dict[str, list[tuple]] = {}
        for cat in _TOPIC_CATEGORY_KEYS:
            entries = []
            for w in cat_map.get(cat, []):
                norm_w = _normalize_text(w).strip()
                low_w = norm_w.lower()
                if not low_w:
                    continue
                is_non_latin = any(ord(c) > 127 for c in norm_w)
                spec = _specificity_cache[lang].get(low_w, 1.0)
                if is_non_latin:
                    esc = re.escape(norm_w)
                    if len(norm_w) <= 2:
                        # Exact Indic word match for tiny 2-char keywords
                        pat = re.compile(rf"(?<!{_INDIC_CHAR_CLASS}){esc}(?!{_INDIC_CHAR_CLASS})")
                    elif len(norm_w) <= 3:
                        # Start boundary + forbid trailing virama/halant conjuncts
                        pat = re.compile(rf"(?<!{_INDIC_CHAR_CLASS}){esc}(?!{_VIRAMA_CLASS})")
                    else:
                        # Start boundary; allow agglutinative Indic suffixes
                        pat = re.compile(rf"(?<!{_INDIC_CHAR_CLASS}){esc}")
                    entries.append(("indic", pat, 2.5 if " " in norm_w else 1.0, spec))
                elif " " in low_w:
                    pat = re.compile(r"\b" + re.escape(low_w) + r"\b")
                    entries.append(("phrase", pat, 2.5, spec))
                else:
                    stem_w = _stem_en(low_w)
                    entries.append(("word", low_w, stem_w, spec))
            lang_entries[cat] = entries
        _compiled_cache[lang] = lang_entries


# ── Cached ML model ──
_model_cache: dict | None = None
_model_mtime: float = -1.0


def _load_model() -> dict | None:
    """Lazily load trained TF-IDF + LR/CNB ensemble from data/model.joblib."""
    global _model_cache, _model_mtime
    if not _MODEL_PATH.exists():
        return None
    try:
        mtime = _MODEL_PATH.stat().st_mtime
        if _model_cache is None or mtime != _model_mtime:
            import joblib
            _model_cache = joblib.load(_MODEL_PATH)
            _model_mtime = mtime
        return _model_cache
    except Exception:
        return None


def _ml_predict_proba(text: str) -> dict[str, float] | None:
    payload = _load_model()
    if not payload:
        return None
    try:
        norm = re.sub(r"\s+", " ", _normalize_text(text).lower()).strip()
        pipe = payload["pipeline"]
        classes = payload["classes"]
        probs = pipe.predict_proba([norm])[0]
        return {cls: float(p) for cls, p in zip(classes, probs)}
    except Exception:
        return None


def _score_compiled(
    norm_text: str,
    lower_text: str,
    word_counts: Counter,
    stem_counts: Counter,
    entries: list[tuple],
) -> tuple[float, int]:
    """Score one category using sublinear TF, specificity, and phrase boost.
    Deduplicates identical canonical stems so singular+plural keyword entries
    (e.g. 'algorithm' and 'algorithms') never double-count the same token."""
    score = 0.0
    distinct_hits = 0
    seen_stems: set[str] = set()
    for entry in entries:
        kind = entry[0]
        if kind == "indic":
            _, pat, weight, spec = entry
            count = len(pat.findall(norm_text))
        elif kind == "phrase":
            _, pat, weight, spec = entry
            count = len(pat.findall(lower_text))
        else:
            _, exact_w, stem_w, spec = entry
            if stem_w in seen_stems:
                continue
            weight = 1.0
            exact_cnt = word_counts.get(exact_w, 0)
            if exact_cnt > 0:
                count = exact_cnt
                seen_stems.add(stem_w)
            else:
                count = stem_counts.get(stem_w, 0)
                if count > 0:
                    weight = 0.9
                    seen_stems.add(stem_w)

        if count > 0:
            distinct_hits += 1
            tf = 1.0 + math.log(count)
            score += tf * weight * spec
    return score, distinct_hits


def _keyword_raw_scores(text: str, lang: str) -> tuple[dict[str, float], dict[str, int]]:
    _load_keywords()
    lang_entries = _compiled_cache.get(lang) or _compiled_cache["en"]
    norm_text = _normalize_text(text)
    lower_text = norm_text.lower()

    latin_words = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_\-/]*", lower_text)
    word_counts = Counter(latin_words)
    stem_counts = Counter(_stem_en(w) for w in latin_words)

    raw: dict[str, float] = {}
    distinct: dict[str, int] = {}
    for cat in _TOPIC_CATEGORY_KEYS:
        sc, dh = _score_compiled(norm_text, lower_text, word_counts, stem_counts, lang_entries.get(cat, []))
        raw[cat] = sc
        distinct[cat] = dh

    # Cross-language code-mixing support (e.g., Kannada doc with English IT section)
    if lang != "en" and len(latin_words) >= 12:
        en_entries = _compiled_cache.get("en", {})
        for cat in _TOPIC_CATEGORY_KEYS:
            en_sc, en_dh = _score_compiled(norm_text, lower_text, word_counts, stem_counts, en_entries.get(cat, []))
            raw[cat] += en_sc
            distinct[cat] += en_dh

    return raw, distinct


def _keyword_score(text: str, lang: str) -> dict:
    raw, distinct = _keyword_raw_scores(text, lang)
    total = sum(raw.values())

    if total < _MIN_KEYWORD_SCORE:
        scores = {cat: 0.0 for cat in _TOPIC_CATEGORY_KEYS}
        scores["general"] = 1.0
        return {"category": "general", "confidence": 0.0, "scores": scores, "is_multi_field": False, "_raw_total": total}

    sorted_cats = sorted(raw, key=raw.get, reverse=True)
    best_cat = sorted_cats[0]
    second_cat = sorted_cats[1] if len(sorted_cats) > 1 else None

    is_multi_field = second_cat is not None and (
        (
            raw[best_cat] >= 2.0
            and raw[second_cat] >= 2.0
            and distinct.get(best_cat, 0) >= 2
            and distinct.get(second_cat, 0) >= 2
            and (raw[second_cat] / raw[best_cat]) >= _MULTI_FIELD_RATIO
        )
        or (
            distinct.get(best_cat, 0) >= 3
            and distinct.get(second_cat, 0) >= 3
            and raw[second_cat] >= 3.0
            and (distinct[second_cat] / distinct[best_cat]) >= 0.65
        )
    )
    if is_multi_field:
        scores = {cat: v / total for cat, v in raw.items()}
        scores["general"] = 1.0
        return {
            "category": "general",
            "confidence": 0.0,
            "scores": scores,
            "is_multi_field": True,
            "multi_field_categories": [best_cat, second_cat],
            "_raw_total": total,
        }

    scores = {cat: v / total for cat, v in raw.items()}
    scores["general"] = 0.0
    return {
        "category": best_cat,
        "confidence": scores[best_cat],
        "scores": scores,
        "is_multi_field": False,
        "_raw_total": total,
    }


def _hybrid_score(text: str, lang: str) -> dict:
    kw = _keyword_score(text, lang)
    raw_total = kw.pop("_raw_total", 0.0)

    # Multi-field docs stay General with explicit multi-field tags.
    if kw.get("is_multi_field"):
        return kw

    ml_probs = _ml_predict_proba(text)
    if not ml_probs:
        return kw

    # Strong keyword evidence (multiple distinct terms or a multi-word phrase):
    # blend primarily keyword + ML reinforcement to resolve ties cleanly.
    if raw_total >= 1.8:
        kw_w, ml_w = 0.72, 0.28
        combined = {
            cat: kw_w * kw["scores"].get(cat, 0.0) + ml_w * ml_probs.get(cat, 0.0)
            for cat in list(_TOPIC_CATEGORY_KEYS) + ["general"]
        }
        # Only let ML override to "general" if keyword score is modest and ML is very sure
        best_topic = max(_TOPIC_CATEGORY_KEYS, key=lambda c: combined[c])
        if raw_total < 2.2 and ml_probs.get("general", 0.0) >= 0.55:
            return {"category": "general", "confidence": ml_probs["general"], "scores": combined, "is_multi_field": False}
        total_topic = sum(combined[c] for c in _TOPIC_CATEGORY_KEYS) or 1.0
        conf = combined[best_topic] / total_topic
        return {"category": best_topic, "confidence": conf, "scores": combined, "is_multi_field": False}

    # Moderate/weak keyword evidence (1 single keyword hit, e.g. stray word):
    # weigh ML more heavily so stray hits in general docs don't misclassify.
    if raw_total >= _MIN_KEYWORD_SCORE:
        kw_w, ml_w = 0.45, 0.55
        combined = {
            cat: kw_w * kw["scores"].get(cat, 0.0) + ml_w * ml_probs.get(cat, 0.0)
            for cat in list(_TOPIC_CATEGORY_KEYS) + ["general"]
        }
        best_cat = max(combined, key=combined.get)
        if best_cat == "general":
            return {"category": "general", "confidence": combined["general"], "scores": combined, "is_multi_field": False}
        total_topic = sum(combined[c] for c in _TOPIC_CATEGORY_KEYS) or 1.0
        return {"category": best_cat, "confidence": combined[best_cat] / total_topic, "scores": combined, "is_multi_field": False}

    # Zero keyword evidence: trust ML only when it clearly favors a topic over general.
    best_cat = max(ml_probs, key=ml_probs.get)
    if best_cat != "general" and ml_probs[best_cat] >= 0.48:
        return {"category": best_cat, "confidence": ml_probs[best_cat], "scores": ml_probs, "is_multi_field": False}
    return {"category": "general", "confidence": ml_probs.get("general", 0.0), "scores": ml_probs, "is_multi_field": False}


@lru_cache(maxsize=1)
def _zero_shot_pipeline():
    from transformers import pipeline
    return pipeline(
        "zero-shot-classification",
        model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
    )


def _zero_shot_score(text: str, lang: str) -> dict:
    classifier = _zero_shot_pipeline()
    english_text = translate_to_english(text[:3000], lang)
    labels = [CATEGORIES[c]["label"] for c in _TOPIC_CATEGORY_KEYS]
    result = classifier(english_text, candidate_labels=labels, multi_label=False)

    label_to_cat = {CATEGORIES[c]["label"]: c for c in _TOPIC_CATEGORY_KEYS}
    scores = {label_to_cat[lbl]: score for lbl, score in zip(result["labels"], result["scores"])}

    sorted_cats = sorted(scores, key=scores.get, reverse=True)
    best_cat = sorted_cats[0]
    second_cat = sorted_cats[1] if len(sorted_cats) > 1 else None

    is_multi_field = (
        second_cat is not None
        and scores[best_cat] > 0
        and scores[second_cat] / scores[best_cat] >= _MULTI_FIELD_RATIO
    )
    if is_multi_field:
        scores["general"] = 1.0
        return {"category": "general", "confidence": scores[best_cat], "scores": scores, "is_multi_field": True}

    if scores[best_cat] < 0.25:
        scores["general"] = 1.0
        return {"category": "general", "confidence": scores[best_cat], "scores": scores, "is_multi_field": False}

    scores["general"] = 0.0
    return {"category": best_cat, "confidence": scores[best_cat], "scores": scores, "is_multi_field": False}


def classify_document(text: str, mode: str = "hybrid") -> dict:
    """Main entry point used by the app."""
    text = (text or "").strip()

    if not text or text.startswith("[No text could be extracted") or text.startswith("[Could not extract"):
        return _make_general_result("en", "empty-document")

    lang = detect_language(text)

    if not is_supported_language(lang):
        return _make_general_result(lang, "unsupported-language")

    if mode == "zero-shot":
        try:
            result = _zero_shot_score(text, lang)
            result["language"] = lang
            result["mode_used"] = "zero-shot"
            result.setdefault("is_multi_field", False)
            return result
        except Exception:
            pass  # fall through to hybrid mode

    if mode == "keyword":
        result = _keyword_score(text, lang)
        result.pop("_raw_total", None)
        result["language"] = lang
        result["mode_used"] = "keyword"
        result.setdefault("is_multi_field", False)
        return result

    result = _hybrid_score(text, lang)
    result["language"] = lang
    result["mode_used"] = "hybrid" if _load_model() else "keyword"
    result.setdefault("is_multi_field", False)
    return result
