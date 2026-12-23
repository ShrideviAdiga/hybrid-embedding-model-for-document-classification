"""
chat.py — "talk to your document" engine, NotebookLM-style.

Pipeline:
  1. chunk the document (modules.utils.chunk_text)
  2. build a TF-IDF index over the chunks (offline, no embedding model
     download required — keeps the app usable with zero internet)
  3. retrieve the top-K chunks most relevant to the user's question
  4. answer, in every case as a short paragraph followed by bullet
     points, targeting 200-400 words, and ALWAYS in English regardless
     of what language the document or the question were written in:
       - with an LLM configured (Anthropic / OpenAI / Grok via .env): a
         real conversational answer grounded in the retrieved chunks
       - without a key: an extractive fallback that surfaces the most
         relevant sentences from the retrieved chunks, translated to
         English, so the feature still works fully offline

One DocumentChatEngine instance is built per uploaded document and kept
in Streamlit session state so re-indexing doesn't happen on every
question.
"""
from __future__ import annotations

from config import CHAT_CHUNK_SIZE, CHAT_CHUNK_OVERLAP, CHAT_TOP_K
from modules import llm
from modules.translate import translate_to_english
from modules.language import detect_language
from modules.utils import chunk_text, split_sentences, format_paragraph_bullets


class DocumentChatEngine:
    def __init__(self, doc_name: str, text: str):
        self.doc_name = doc_name
        self.text = text
        self.lang = detect_language(text)
        self.chunks = chunk_text(text, CHAT_CHUNK_SIZE, CHAT_CHUNK_OVERLAP) or [text[:CHAT_CHUNK_SIZE]]
        self._vectorizer = None
        self._matrix = None
        self._build_index()

    def _build_index(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._vectorizer = TfidfVectorizer(max_features=8000)
        try:
            self._matrix = self._vectorizer.fit_transform(self.chunks)
        except ValueError:
            self._vectorizer = None
            self._matrix = None

    def retrieve(self, query: str, top_k: int = CHAT_TOP_K) -> list[str]:
        if self._vectorizer is None:
            return self.chunks[:top_k]
        from sklearn.metrics.pairwise import cosine_similarity
        q_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._matrix).ravel()
        top_idx = sims.argsort()[::-1][:top_k]
        return [self.chunks[i] for i in top_idx if sims[i] > 0] or self.chunks[:top_k]

    def answer(self, query: str) -> dict:
        context_chunks = self.retrieve(query)
        context = "\n\n---\n\n".join(context_chunks)

        if llm.is_available():
            try:
                answer_text = self._llm_answer(query, context)
                return {"answer": answer_text, "method": llm.active_provider(), "sources": context_chunks}
            except Exception:
                pass  # fall through to the offline path

        answer_text = self._offline_answer(query, context_chunks)
        return {"answer": answer_text, "method": "offline", "sources": context_chunks}

    def _offline_answer(self, query: str, context_chunks: list[str]) -> str:
        """No-LLM fallback: pull the sentences most relevant to the query
        by keyword overlap, translate them to English, and format as a
        paragraph + bullet points — still useful, just not conversational."""
        query_words = {w.lower() for w in query.split() if len(w) > 2}
        candidates = []
        for chunk in context_chunks:
            for sent in split_sentences(chunk):
                overlap = sum(1 for w in query_words if w in sent.lower())
                candidates.append((overlap, sent))

        candidates.sort(key=lambda x: x[0], reverse=True)
        relevant = [s for score, s in candidates if score > 0]
        if not relevant:
            relevant = [s for _, s in candidates[:8]]
        relevant = relevant[:12]

        combined = " ".join(relevant)
        # Always force English translation regardless of the detected language,
        # mirroring the same guarantee in summarizer.py: even if langdetect
        # returns "en" for a non-English document, the translator pipeline
        # will still run and ensure the answer comes back in English.
        english_text = translate_to_english(combined, self.lang, force_english=True)
        english_sentences = split_sentences(english_text)
        return format_paragraph_bullets(english_sentences)

    def _llm_answer(self, query: str, context: str) -> str:
        prompt = (
            "You are answering a question about a single uploaded document, "
            "using only the excerpts below (which may be written in a "
            "language other than English). ALWAYS reply in clear, simple "
            "English, even if the document or the question is in another "
            "language — never answer in that other language. If the answer "
            "isn't in the excerpts, say so plainly instead of guessing. "
            "Structure your answer as a short paragraph followed by 3-5 "
            "bullet points, with a total length between 200 and 400 "
            "words.\n\n"
            f"DOCUMENT EXCERPTS:\n{context}\n\nQUESTION: {query}"
        )
        return llm.generate(prompt, max_tokens=700)
