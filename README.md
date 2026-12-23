# 📂 DocClassifier — Multilingual Document Classifier & Chat Assistant

A real, runnable app — not a mockup. It:

- **Actually extracts text** from PDF, DOCX, TXT, MD, CSV, XLSX, PPTX, and
  images (via OCR), instead of guessing from the filename.
- **Actually classifies** documents into **Sports, Politics, Technology,

  Business, Health** — in **English, Hindi, Tamil, Telugu, Kannada, and
  Malayalam**.
- **Actually saves files** to a real folder on your computer (or lets you
  download an organized `.zip`).
- **Summarizes every document in plain English** — always, regardless of
  what language it was written in — as a short paragraph followed by
  bullet points, roughly 200–400 words.
- **Lets you chat with your documents**, NotebookLM-style: every answer is
  grounded in the actual file content, always in English, formatted the
  same way (paragraph + bullet points, ~200–400 words), with source
  excerpts shown for transparency.
- **Generates insight cards**: word count, reading time, estimated page
  count, a plain-language readability level, top keywords, and
  duplicate-file detection across your upload batch.
- **A clear "Documents by Category" chart** — a labeled bar chart plus a
  plain-language breakdown table and a one-line takeaway, not just a bare
  axis.

Everything is organized into independent modules (`/modules`) so you can
read, test, or extend each piece on its own.

---

## 1. Quick start

```bash
# 1. Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

Your browser opens at `http://localhost:8501`. The app works out of the
box with no API keys — classification and offline summaries/chat all run
locally, with only a translation step (no API key needed) reaching the
internet.

### Try it immediately
Sample multilingual test documents are included in `/sample_docs`:
- `sample_sports_en.txt` (English, Sports)
- `sample_health_hi.txt` (Hindi, Health)
- `sample_technology_kn.txt` (Kannada, Technology)

Drop them into the **Upload & Classify** tab to see the pipeline work
end-to-end in under a minute.

---

## 2. Classification

Documents are classified instantly using curated per-language,
per-category keyword lists — fully offline, no setup, no waiting. There
used to be a "Smart Mode" toggle in the sidebar for an optional
zero-shot AI model, but it added confusing jargon to the UI for little
practical benefit, so it's been removed from the interface. The
zero-shot engine still lives in `modules/classifier.py` if you want to
wire it back in for your own use — see the code comments there.

---

## 3. Summaries & chat are always in English

Regardless of what language a document is written in, both the
**Summary** panel and **Chat with a Document** answers are always
returned in clear, plain English, formatted the same way: a short intro
paragraph followed by bullet points, targeting roughly 200–400 words.

This works in two ways:

- **Offline (default)**: the app extracts the most important sentences
  from the document (TF-IDF ranking) and translates them to English
  using a free translation service — no API key required, just an
  internet connection for that one translation step.
- **With an LLM configured** (see below): the model reads the document
  directly and writes a fluent English summary / answer in the same
  paragraph + bullets shape — generally more natural and precise.

If there's truly no internet connection available at all *and* no LLM
key configured, translation silently falls back to the original
language rather than crashing — but in normal use (a laptop with
internet) you'll always get English output.

---

## 4. Optional: richer chat & summaries with an LLM (Anthropic, OpenAI, or Grok)

By default, summaries and chat use the fully offline extractive engine
described above. To get more natural, conversational answers instead:

1. Copy `.env.example` to `.env`
2. Add **one** key:
   ```
   ANTHROPIC_API_KEY=sk-ant-...
   ```
   or
   ```
   OPENAI_API_KEY=sk-...
   ```
   or
   ```
   GROK_API_KEY=xai-...
   ```
3. Uncomment `anthropic` or `openai` in `requirements.txt` and
   `pip install -r requirements.txt` again. (Grok reuses the `openai`
   package, since Grok's API speaks the same protocol — just installing
   `openai` is enough for both OpenAI and Grok.)

**Keys are only ever read from `.env` / environment variables — there is
no key input field inside the app itself**, so nothing sensitive can end
up visible on screen, in a screenshot, or in a screen-share.

If more than one key is set, the app picks **Anthropic first, then
OpenAI, then Grok**.

---

## 5. Project structure

```
docclassifier/
├── app.py                    # Streamlit UI — 4 tabs (Upload, Chat, Insights, Save)
├── config.py                 # Central settings (categories, languages, paths, keys)
├── requirements.txt
├── .env.example
├── README.md
├── MASTER_PROMPT.md           # Prompt describing this whole build — reuse or extend it
├── data/
│   └── keywords_multilingual.json   # Curated keyword sets: 5 categories × 6 languages
├── sample_docs/               # Ready-to-test multilingual sample files
└── modules/
    ├── extraction.py          # Text extraction: pdf, docx, txt, csv, xlsx, pptx, image OCR
    ├── language.py            # Language detection (Unicode-script sniffing + langdetect)
    ├── classifier.py          # Hybrid keyword / zero-shot classification engine
    ├── translate.py            # Shared "translate anything to English" helper
    ├── llm.py                  # Unified Anthropic / OpenAI / Grok(xAI) client
    ├── summarizer.py           # Always-English summary (LLM or offline extractive)
    ├── chat.py                  # RAG-style document chat engine (always English)
    ├── insights.py              # Insight cards (pages, readability, keywords) + duplicates
    ├── storage.py                # Real save-to-disk + zip export
    └── utils.py                   # Shared helpers (chunking, sentence splitting, formatting)
```

---

## 6. What's in an Insight Card

For every classified document, the **Insights** tab shows:

- **Category & confidence** — what topic it was filed under, and how sure
  the classifier was
- **Word count**, **reading time**, and **estimated page count**
- **Readability** — a plain-language label ("Easy to read", "Moderate
  detail", "Dense / detailed") based on average sentence length, so a
  non-technical user knows what they're in for before opening the file
- **Top keywords** — the words that come up most often, script-agnostic
  so it works the same across all 6 supported languages
- **Duplicate detection** — if two uploaded files have identical content,
  you'll see a warning above the results

The **"Documents by Category"** chart below the cards is a labeled bar
chart (not just axes) with an accompanying table showing each category's
share of your batch, plus a one-line takeaway like *"Business is your
most common topic — 3 of 5 files (60%)."* — meant to be understandable
at a glance, even for someone who doesn't read charts often.

---

## 7. Extending with a real Kaggle dataset

The keyword lists in `data/keywords_multilingual.json` were hand-curated
to work offline with zero setup. If you want to train a proper supervised
classifier on labeled news data instead:

1. Download a multi-class news dataset from Kaggle, e.g. search for
   **"BBC News Classification"** (English) or **"Indian language news
   dataset"** for Hindi/Tamil/Telugu/Kannada/Malayalam coverage.
2. Place the CSV in a new `dataset/` folder.
3. Add a `modules/train_classifier.py` script that vectorizes the text
   (TF-IDF, same as `summarizer.py`/`chat.py` already use) and trains a
   `LogisticRegression` or `LinearSVC` from `scikit-learn`.
4. Save the trained model with `joblib` and load it from `classifier.py`
   as a third mode alongside `keyword` (Quick) and `zero-shot` (Smart).

---

## 8. Notes on "saving to your computer"

The **📁 Save to Computer** tab has two real save paths:

- **Option A** writes directly into a folder you choose (default:
  `~/Documents/DocClassifier_Organized/<Category>/filename`), because
  Streamlit runs as a local process on your own machine — this is a
  genuine, permanent file write.
- **Option B** downloads a `.zip` with the same folder structure through
  your browser, which also works if you deploy this app to a remote
  server, where direct filesystem writes wouldn't reach your local disk.

---

## 9. Running in VS Code or Antigravity

1. Unzip the project and open the folder.
2. Open an integrated terminal.
3. Run the Quick Start commands above.
4. Both editors detect `streamlit run app.py` as a runnable entry point —
   or just use the terminal command directly for full control over the
   browser tab it opens.
