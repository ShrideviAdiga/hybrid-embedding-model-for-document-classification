"""Small shared helpers used across modules."""
from __future__ import annotations
import hashlib
import re


def format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 ** 2:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / 1024 ** 2:.1f} MB"


def file_hash(data: bytes) -> str:
    """Content hash, used for duplicate-file detection."""
    return hashlib.sha256(data).hexdigest()


def split_sentences(text: str) -> list[str]:
    """Lightweight, dependency-free sentence splitter that works reasonably
    across Latin and Indic scripts (splits on ., !, ?, and the Hindi/Indic
    danda '।')."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?।॥])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """Character-based sliding-window chunking with overlap, sentence-aware
    where possible so we don't cut a sentence in half at a chunk boundary."""
    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks = []
    current = ""
    for sent in sentences:
        if len(current) + len(sent) + 1 <= chunk_size:
            current = f"{current} {sent}".strip()
        else:
            if current:
                chunks.append(current)
            # start new chunk, carrying over a bit of overlap from the tail
            tail = current[-overlap:] if overlap and current else ""
            current = f"{tail} {sent}".strip()
    if current:
        chunks.append(current)
    return chunks


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def reading_time_minutes(text: str, wpm: int = 200) -> int:
    wc = word_count(text)
    return max(1, round(wc / wpm))


def top_keywords(text: str, n: int = 10) -> list[str]:
    """Very lightweight frequency-based keyword extraction, script-agnostic.
    Filters extremely short tokens and a small English stop-word list; for
    Indic scripts stop-words are less critical since function words tend to
    be short and get filtered by length anyway."""
    stop = {
        "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "for",
        "is", "are", "was", "were", "with", "as", "by", "at", "from", "that",
        "this", "it", "be", "has", "have", "had", "not", "will", "can",
    }
    tokens = re.findall(r"[\w\u0900-\u0D7F]+", text.lower())
    freq: dict[str, int] = {}
    for tok in tokens:
        if len(tok) < 3 or tok in stop or tok.isdigit():
            continue
        freq[tok] = freq.get(tok, 0) + 1
    ranked = sorted(freq.items(), key=lambda kv: kv[1], reverse=True)
    return [w for w, _ in ranked[:n]]


def format_paragraph_bullets(sentences: list[str], min_words: int = 200, max_words: int = 400) -> str:
    """Turn a flat list of (already-English) sentences into a short intro
    paragraph followed by bullet points, aiming for a total length between
    min_words and max_words. This is the shared output shape used by both
    the summarizer and the chat engine's offline fallback, so answers read
    the same way whether or not an LLM is configured.

    Best-effort: with very short source documents the result may land
    under min_words rather than padding with invented content, and with
    very long input it stops adding bullets once max_words is reached."""
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return "(Not enough content available to summarize.)"

    intro_count = 2 if len(sentences) > 3 else 1
    intro = " ".join(sentences[:intro_count])
    bullet_pool = sentences[intro_count:] or sentences[:1]

    bullets: list[str] = []
    total_words = word_count(intro)
    for sent in bullet_pool:
        if bullets and total_words >= max_words:
            break
        bullets.append(sent)
        total_words += word_count(sent)

    if not bullets:
        bullets = bullet_pool[:1]

    bullet_block = "\n".join(f"- {b}" for b in bullets)
    return f"{intro}\n\n{bullet_block}"
