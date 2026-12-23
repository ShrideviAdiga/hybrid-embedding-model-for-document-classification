"""
insights.py — the "standout" module: turns raw extracted text into a
quick at-a-glance insight card, so a user can understand a document's
shape without opening it — word count, reading time, estimated page
count, a plain-language readability level, and top keywords. Also
implements duplicate-file detection across an upload batch using
content hashing.
"""
from __future__ import annotations

from modules.utils import word_count, reading_time_minutes, top_keywords, file_hash, split_sentences
from modules.language import detect_language, language_label

WORDS_PER_PAGE = 275  # a common estimate for a typical printed page


def build_insight_card(text: str) -> dict:
    lang = detect_language(text)
    wc = word_count(text)
    sentences = split_sentences(text)
    avg_sentence_len = (wc / len(sentences)) if sentences else 0

    if avg_sentence_len == 0:
        complexity = "Not enough text to judge"
    elif avg_sentence_len < 12:
        complexity = "Easy to read"
    elif avg_sentence_len < 20:
        complexity = "Moderate detail"
    else:
        complexity = "Dense / detailed"

    return {
        "language": lang,
        "language_label": language_label(lang),
        "word_count": wc,
        "reading_time_min": reading_time_minutes(text),
        "estimated_pages": max(1, round(wc / WORDS_PER_PAGE)),
        "complexity": complexity,
        "top_keywords": top_keywords(text, n=8),
    }


def find_duplicates(files: list[tuple[str, bytes]]) -> dict[str, list[str]]:
    """Group filenames that share identical content (same hash)."""
    groups: dict[str, list[str]] = {}
    for name, data in files:
        h = file_hash(data)
        groups.setdefault(h, []).append(name)
    return {h: names for h, names in groups.items() if len(names) > 1}
