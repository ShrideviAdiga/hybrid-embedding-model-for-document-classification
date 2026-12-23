"""
language.py — detects which of the 6 supported languages a document is
written in. Falls back to Unicode-block sniffing (works even if the
`langdetect` package isn't installed) since every Indic script in our
supported set occupies its own Unicode range and is trivial to
fingerprint without any ML model.

If the detected language is not one of the 6 supported languages, the
raw langdetect code is returned (e.g. 'fr', 'ja', 'ar') so the caller
can decide how to handle unsupported languages — typically by routing
the document into the "General Files" category.
"""
from config import SUPPORTED_LANGUAGES

# (start, end) inclusive Unicode code point ranges for each script.
_SCRIPT_RANGES = {
    "hi": (0x0900, 0x097F),  # Devanagari (Hindi, Marathi...)
    "ta": (0x0B80, 0x0BFF),  # Tamil
    "te": (0x0C00, 0x0C7F),  # Telugu
    "kn": (0x0C80, 0x0CFF),  # Kannada
    "ml": (0x0D00, 0x0D7F),  # Malayalam
}

# ISO 639-1 language names for display when showing unsupported languages.
_LANGUAGE_NAMES = {
    "af": "Afrikaans", "ar": "Arabic", "bg": "Bulgarian", "bn": "Bengali",
    "ca": "Catalan", "cs": "Czech", "cy": "Welsh", "da": "Danish",
    "de": "German", "el": "Greek", "es": "Spanish", "et": "Estonian",
    "fa": "Persian", "fi": "Finnish", "fr": "French", "gu": "Gujarati",
    "he": "Hebrew", "hr": "Croatian", "hu": "Hungarian", "id": "Indonesian",
    "it": "Italian", "ja": "Japanese", "ko": "Korean", "lt": "Lithuanian",
    "lv": "Latvian", "mk": "Macedonian", "mr": "Marathi", "ms": "Malay",
    "ne": "Nepali", "nl": "Dutch", "no": "Norwegian", "pa": "Punjabi",
    "pl": "Polish", "pt": "Portuguese", "ro": "Romanian", "ru": "Russian",
    "sk": "Slovak", "sl": "Slovenian", "so": "Somali", "sq": "Albanian",
    "sv": "Swedish", "sw": "Swahili", "th": "Thai", "tl": "Tagalog",
    "tr": "Turkish", "uk": "Ukrainian", "ur": "Urdu", "vi": "Vietnamese",
    "zh-cn": "Chinese (Simplified)", "zh-tw": "Chinese (Traditional)",
}


def detect_language(text: str) -> str:
    """Return a language code.

    If the document is in one of the 6 SUPPORTED_LANGUAGES, returns that
    code (e.g. 'en', 'hi', 'ta').  Otherwise returns the raw langdetect
    code (e.g. 'fr', 'ja') so the classifier can route unsupported
    languages to the general category.  Only falls back to 'en' when
    detection truly cannot determine anything.
    """
    text = (text or "").strip()
    if not text:
        return "en"

    # 1. Fast, dependency-free script sniffing — count characters per script.
    counts = {code: 0 for code in _SCRIPT_RANGES}
    for ch in text[:5000]:
        cp = ord(ch)
        for code, (lo, hi) in _SCRIPT_RANGES.items():
            if lo <= cp <= hi:
                counts[code] += 1
                break

    best_code, best_count = max(counts.items(), key=lambda kv: kv[1])
    if best_count >= 5:  # enough non-Latin characters seen to be confident
        return best_code

    # 2. Otherwise try langdetect for a second opinion.
    try:
        from langdetect import detect
        code = detect(text[:3000])
        if code in SUPPORTED_LANGUAGES:
            return code
        if code.startswith("hi"):
            return "hi"
        # Return the actual detected code even if unsupported, so the
        # classifier knows this is NOT English and can route to general.
        return code
    except Exception:
        pass

    return "en"


def is_supported_language(code: str) -> bool:
    """Return True if the language code is one of the 6 supported languages."""
    return code in SUPPORTED_LANGUAGES


def language_label(code: str) -> str:
    """Return a human-readable label for any language code."""
    if code in SUPPORTED_LANGUAGES:
        return SUPPORTED_LANGUAGES[code]
    return _LANGUAGE_NAMES.get(code, code.upper())
