"""
summarizer.py — produces an English-language summary of a document,
regardless of what language the source document is written in.

Output shape (always the same, whether from an LLM or the offline
path): a short introductory paragraph followed by a handful of bullet
points, targeting roughly 200-400 words total.

Path 1 — LLM available (Anthropic, OpenAI, or Grok/xAI — whichever key
is set in .env): asks the model directly for an English, paragraph +
bullets summary in the target length.

Path 2 — fully offline fallback: ranks the document's own sentences by
TF-IDF weight (extractive summarization, no model download needed),
translates the selected sentences to English, and formats them into
the same paragraph + bullets shape.
"""
from __future__ import annotations

from modules import llm
from modules.translate import translate_to_english
from modules.language import detect_language
from modules.utils import split_sentences, format_paragraph_bullets


# Minimum fraction of ASCII characters for a text block to be considered
# already-English (Latin script). Below this threshold we always translate.
_MIN_ENGLISH_ASCII_RATIO = 0.70


def _is_english_text(text: str) -> bool:
    """Heuristic: True if the text looks like it is already in English/Latin
    script — i.e. the vast majority of its characters are ASCII printable."""
    if not text:
        return True
    printable_ascii = sum(1 for c in text if 32 <= ord(c) < 128)
    return printable_ascii / len(text) >= _MIN_ENGLISH_ASCII_RATIO


def summarize(text: str) -> dict:
    text = (text or "").strip()
    if not text:
        return {"summary": "(No text to summarize.)", "method": "none"}

    if llm.is_available():
        try:
            return {"summary": _llm_summary(text), "method": llm.active_provider()}
        except Exception:
            pass  # fall back silently to the offline path

    return {"summary": _offline_summary(text), "method": "offline"}


def _llm_summary(text: str) -> str:
    prompt = (
        "Summarize the following document for someone who hasn't read it. "
        "ALWAYS reply in clear, simple English — even if the document is "
        "written in another language, never answer in that language. "
        "Structure your response as a short introductory paragraph (2-3 "
        "sentences) followed by 4-6 bullet points covering the key facts, "
        "figures, and takeaways. Keep the total length between 200 and "
        "400 words. Only use information that is actually in the "
        "document.\n\n"
        f"DOCUMENT:\n{text[:12000]}"
    )
    return llm.generate(prompt, max_tokens=700)


def _offline_summary(text: str) -> str:
    from sklearn.feature_extraction.text import TfidfVectorizer
    import numpy as np

    lang = detect_language(text)
    sentences = split_sentences(text)
    if not sentences:
        return "(No text to summarize.)"

    # Pull enough of the highest-signal sentences that, once translated,
    # we should land close to the 200-400 word target.
    num_sentences = min(len(sentences), max(8, len(sentences) // 4))
    if len(sentences) <= num_sentences:
        chosen = sentences
    else:
        vectorizer = TfidfVectorizer(max_features=4000)
        try:
            matrix = vectorizer.fit_transform(sentences)
            scores = np.asarray(matrix.sum(axis=1)).ravel()
            top_idx = sorted(scores.argsort()[-num_sentences:])
            chosen = [sentences[i] for i in top_idx]
        except ValueError:
            chosen = sentences[:num_sentences]

    combined = " ".join(chosen)

    # ── Force English translation ──────────────────────────────────────
    # Always translate, even when lang == "en", because:
    #   • langdetect can misidentify short/mixed texts as English.
    #   • We want every summary output to be guaranteed English.
    english_text = translate_to_english(combined, lang, force_english=True)

    # Safety net: if the returned text is still non-Latin (e.g. every
    # translation service was unavailable), make one more attempt with
    # source_lang="auto" so the HTTP tier can auto-detect the script.
    if not _is_english_text(english_text):
        english_text = translate_to_english(combined, "auto", force_english=True)

    # Final guard: if translation still failed, surface a clear message
    # instead of a foreign-language summary.
    if not _is_english_text(english_text):
        english_text = (
            "[Translation unavailable — please check your internet connection. "
            "The document appears to be in a non-English language.] "
            + english_text[:500]
        )

    english_sentences = split_sentences(english_text)
    return format_paragraph_bullets(english_sentences)
