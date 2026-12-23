# Master Prompt — DocClassifier

Use this prompt (in Claude, Antigravity, Cursor, or any coding assistant)
to regenerate this project from scratch, or as a spec when asking an AI
to extend it further.

---

## Prompt

> Build a real, runnable Python project called **DocClassifier** — a
> multilingual document classifier and document-chat assistant. Deliver
> it as a Streamlit app organized into independent modules, with a
> requirements.txt, README, and .env.example. Do not simulate anything —
> every feature must actually work end to end.
>
> **Core requirements:**
>
> 1. **Upload & extract**: accept PDF, DOCX, TXT, MD, CSV, XLSX, PPTX, and
>    image files. Actually extract real text content from each format —
>    pypdf for PDF, python-docx for DOCX, pandas/openpyxl for
>    spreadsheets, python-pptx for slides, and optional pytesseract OCR
>    for images.
>
> 2. **Multilingual classification**: classify each document into one of
>    5 categories — **Sports, Politics, Technology, Business, Health** —
>    and support 6 languages — **English, Hindi, Tamil, Telugu, Kannada,
>    Malayalam**. Detect language via Unicode script sniffing (no ML
>    model required for the 5 Indic scripts), then classify using:
>      - a fast, fully offline "Quick Mode" using curated per-language,
>        per-category keyword lists, and
>      - an optional, more accurate "Smart Mode" that translates
>        non-English text to English and runs a pretrained multilingual
>        zero-shot NLI model against the 5 category labels — with
>        automatic fallback to Quick Mode if optional dependencies
>        aren't installed or the call fails.
>    Present both modes to the user in plain language (no jargon like
>    "zero-shot" or "offline" in the UI copy itself) — e.g. "Quick Mode"
>    vs "Smart Mode", with a one-line explanation of the tradeoff.
>
> 3. **Real storage, not simulation**: write files into
>    `<output_dir>/<Category>/<filename>` on the user's own disk
>    (deduplicating filenames instead of overwriting), AND offer a `.zip`
>    download button with the same folder structure.
>
> 4. **Chat with your document (NotebookLM-style)**: chunk the extracted
>    text, build a TF-IDF retrieval index, retrieve the top-K relevant
>    chunks for a user's question, and answer either via an LLM (grounded
>    strictly in the retrieved excerpts) or via a fully offline
>    extractive fallback. **Every answer must always be in English**,
>    regardless of the document's or question's language, formatted as a
>    short paragraph followed by 3-5 bullet points, targeting a total
>    length of 200-400 words. Show the source excerpts used for
>    transparency.
>
> 5. **Summarization**: same always-English, paragraph + bullets,
>    200-400-word shape as chat answers — via an LLM if configured,
>    otherwise an offline TF-IDF-ranked extractive summary translated to
>    English and reformatted into that same shape.
>
> 6. **LLM provider support**: support **Anthropic Claude, OpenAI, and
>    Grok (xAI)** as interchangeable optional backends for summarization
>    and chat, selected automatically based on which API key is present
>    in a `.env` file (Anthropic first, then OpenAI, then Grok — Grok
>    reuses the OpenAI SDK pointed at `https://api.x.ai/v1` since it
>    speaks the same protocol). **Never expose an API key input field
>    inside the app UI itself** — keys are configured only via
>    environment variables / `.env`, so nothing sensitive is ever visible
>    on screen.
>
> 7. **Insight cards**: for every document, surface category + confidence,
>    word count, estimated reading time, estimated page count, a
>    plain-language readability label (e.g. "Easy to read" / "Moderate
>    detail" / "Dense / detailed" based on average sentence length), and
>    top keywords (frequency-based, script-agnostic). Detect duplicate
>    uploads via content hashing across the batch. Do not include a
>    sentiment/"tone" field — it isn't reliably useful.
>
> 8. **A clear, labeled "Documents by Category" chart**: not a bare axis
>    — use a labeled bar chart (value labels on each bar, a real title,
>    axis titles) plus a small breakdown table (category, count, % share)
>    and a one-line, plain-English takeaway ("X is your most common
>    topic — N of M files"). It should be understandable to someone with
>    no data-analysis background, and should explain what decision it
>    helps the user make (e.g. whether to split a folder further).
>
> 9. **Clean product framing**: hide the underlying framework's default
>    chrome (e.g. Streamlit's hamburger menu / "Deploy" button) via CSS
>    so the app reads as a standalone product. Avoid referencing other
>    products by name in the UI copy (e.g. don't say "like NotebookLM" in
>    a user-facing caption). Keep sidebar copy minimal — no filler
>    taglines, no restating what's already obvious from the section
>    headers.
>
> 10. **Modularity & graceful degradation**: split code into clearly
>     separated modules (extraction, language, classification,
>     translation, LLM client, summarization, chat, insights, storage,
>     utils). Every optional dependency (LLM keys, zero-shot model, OCR,
>     translation) must be genuinely optional — the app should install
>     and run with just the core requirements, and silently fall back
>     rather than crashing when an optional feature isn't configured or
>     isn't reachable (no internet, missing package, etc).
>
> 11. **Deliverable**: a zip of the full project, ready to `pip install
>     -r requirements.txt && streamlit run app.py` inside VS Code or
>     Antigravity, plus a README explaining setup, both classification
>     modes, how to add an LLM key for each of the three supported
>     providers, and how to extend the keyword-based classifier into a
>     supervised model trained on a Kaggle dataset later.

---

## Notes for whoever picks this prompt up next

- The keyword lists in `data/keywords_multilingual.json` are a
  hand-curated starting point, not a scientifically validated dataset —
  expand them (or replace Quick Mode entirely with a trained classifier)
  if you need production-grade accuracy.
- Smart Mode is deliberately optional/commented-out in `requirements.txt`
  because `torch`+`transformers` are large downloads; don't make them
  required dependencies for the base app to run.
- The "always English" guarantee for summaries/chat depends on either an
  LLM key being configured, or on `deep-translator` reaching the internet
  (no API key needed for that). With zero internet and no LLM key, the
  offline path silently falls back to the document's original language
  rather than crashing — document this tradeoff rather than hiding it.
- Never hardcode API keys into the repo, and never add a key input field
  back into the UI — `config.py` reads them from environment variables /
  `.env` only.
