"""
translate.py — shared helper for translating any text into English.
Used by the summarizer, classifier (zero-shot mode), and chat engine.

Translation strategy — tiers tried in order until one succeeds:

  Tier 1 — MyMemoryTranslator (deep_translator)
            Free, reliable, no API key, works with explicit language codes.
            This is the PRIMARY translator.

  Tier 2 — googletrans (if installed)
            Uses Google Translate's internal API via httpx.
            Good fallback when MyMemory quota is exhausted.

  Tier 3 — Google Translate public HTTP endpoint (requests)
            Direct HTTP call with browser User-Agent headers.
            May return 429 when the IP is rate-limited by Google.

  Tier 4 — deep_translator.GoogleTranslator
            Last resort; prone to TooManyRequests errors.

  Fallback — original text is returned unchanged only if every tier
             fails.  The summarizer detects this and shows a clear
             "[Translation unavailable]" notice instead of silently
             outputting a foreign-language summary.
"""
from __future__ import annotations

import time

# ---------------------------------------------------------------------------
# Language code maps
# ---------------------------------------------------------------------------

# MyMemory needs "xx-YY" locale codes; map our ISO-639-1 codes.
_MYMEMORY_LANG: dict[str, str] = {
    "en": "en-GB",
    "hi": "hi-IN",
    "ta": "ta-IN",
    "te": "te-IN",
    "kn": "kn-IN",
    "ml": "ml-IN",
    "auto": "hi-IN",   # safe default when language is unknown
}

# googletrans / Google HTTP use plain ISO-639-1 codes.
_GOOGLE_LANG: dict[str, str] = {
    "en": "en", "hi": "hi", "ta": "ta",
    "te": "te", "kn": "kn", "ml": "ml",
    "auto": "auto",
}


# ---------------------------------------------------------------------------
# Individual tier implementations
# ---------------------------------------------------------------------------

def _tier1_mymemory(text: str, source_lang: str) -> str:
    """MyMemory — primary, most reliable tier (no rate-limit issues)."""
    from deep_translator import MyMemoryTranslator

    sl = _MYMEMORY_LANG.get(source_lang, "hi-IN")
    # MyMemory has a 500-char limit per request — split if needed.
    MAX_CHARS = 490
    if len(text) <= MAX_CHARS:
        result = MyMemoryTranslator(source=sl, target="en-GB").translate(text)
        if not result or not result.strip():
            raise ValueError("Empty result from MyMemory")
        return result.strip()

    # Chunk into sentences so we don't cut words mid-stream.
    import re
    parts = re.split(r"(?<=[.!?।॥])\s+", text)
    translated_parts: list[str] = []
    current_chunk = ""
    for part in parts:
        if len(current_chunk) + len(part) + 1 <= MAX_CHARS:
            current_chunk = (current_chunk + " " + part).strip()
        else:
            if current_chunk:
                r = MyMemoryTranslator(source=sl, target="en-GB").translate(current_chunk)
                translated_parts.append((r or current_chunk).strip())
                time.sleep(0.3)
            current_chunk = part
    if current_chunk:
        r = MyMemoryTranslator(source=sl, target="en-GB").translate(current_chunk)
        translated_parts.append((r or current_chunk).strip())

    return " ".join(translated_parts)


def _tier2_googletrans(text: str, source_lang: str) -> str:
    """googletrans library — second tier fallback."""
    from googletrans import Translator  # type: ignore[import]
    translator = Translator()
    sl = _GOOGLE_LANG.get(source_lang, "auto")
    result = translator.translate(text[:5000], src=sl, dest="en")
    if not result or not result.text or not result.text.strip():
        raise ValueError("Empty result from googletrans")
    return result.text.strip()


def _tier3_http(text: str, source_lang: str) -> str:
    """Direct HTTP to Google Translate public endpoint."""
    import requests

    sl = _GOOGLE_LANG.get(source_lang, "auto")
    url = "https://translate.googleapis.com/translate_a/single"
    params = {"client": "gtx", "sl": sl, "tl": "en", "dt": "t", "q": text}
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }
    resp = requests.get(url, params=params, headers=headers, timeout=10)
    if resp.status_code == 429:
        raise RuntimeError("Google HTTP API rate-limited (429)")
    resp.raise_for_status()
    data = resp.json()
    parts = []
    if isinstance(data, list) and data and isinstance(data[0], list):
        for item in data[0]:
            if isinstance(item, list) and item and isinstance(item[0], str):
                parts.append(item[0])
    result = "".join(parts).strip()
    if not result:
        raise ValueError("Empty translation from Google HTTP API")
    return result


def _tier4_deep_google(text: str) -> str:
    """deep_translator GoogleTranslator — last resort, may be rate-limited."""
    from deep_translator import GoogleTranslator
    from deep_translator.exceptions import TooManyRequests

    for attempt in range(2):
        try:
            result = GoogleTranslator(source="auto", target="en").translate(text)
            if result and result.strip():
                return result.strip()
            raise ValueError("Empty result")
        except TooManyRequests:
            time.sleep(3 * (attempt + 1))
        except Exception:
            break
    raise RuntimeError("deep_translator GoogleTranslator failed")


# ---------------------------------------------------------------------------
# Single-chunk translator — tries all four tiers in order
# ---------------------------------------------------------------------------

def _translate_chunk(chunk: str, source_lang: str) -> str:
    """Translate one chunk of text through the tier cascade."""
    # Tier 1: MyMemory (primary — most reliable)
    try:
        return _tier1_mymemory(chunk, source_lang)
    except Exception:
        pass

    # Tier 2: googletrans (if installed)
    try:
        return _tier2_googletrans(chunk, source_lang)
    except Exception:
        pass

    # Tier 3: Google HTTP (may 429 on rate-limited IPs)
    try:
        return _tier3_http(chunk, source_lang)
    except Exception:
        pass

    # Tier 4: deep_translator Google
    try:
        return _tier4_deep_google(chunk)
    except Exception:
        pass

    return chunk  # all tiers failed — return original


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def translate_to_english(
    text: str,
    source_lang: str = "auto",
    force_english: bool = False,
) -> str:
    """Translate *text* to English and return the result.

    Args:
        text:         Input text to translate.
        source_lang:  ISO 639-1 code (``"hi"``, ``"ta"`` …) or ``"auto"``.
        force_english: When ``True``, translate even when source_lang is
                       ``"en"`` — a safety net for misdetected languages.

    Returns:
        English translation, or the original text if all services fail.
    """
    if not text or not text.strip():
        return text

    if source_lang == "en" and not force_english:
        return text  # already English — skip translation entirely

    # MyMemory has a hard 500-char limit, so we split larger texts into
    # sentence-aware chunks of ≤ 450 chars before calling the tier cascade.
    import re
    MAX_CHUNK = 450
    sentences = re.split(r"(?<=[.!?।॥])\s+", text.strip())

    translated_parts: list[str] = []
    current = ""
    for sent in sentences:
        if len(current) + len(sent) + 1 <= MAX_CHUNK:
            current = (current + " " + sent).strip()
        else:
            if current:
                translated_parts.append(_translate_chunk(current, source_lang))
                time.sleep(0.2)
            current = sent[:MAX_CHUNK]   # hard-truncate runaway sentences

    if current:
        translated_parts.append(_translate_chunk(current, source_lang))

    result = " ".join(t for t in translated_parts if t and t.strip())
    return result if result.strip() else text
