"""
DocClassifier — Multilingual Document Classifier & Chat Assistant
====================================================================
Run with:  streamlit run app.py

Modules used (see /modules):
  extraction.py  — pulls text out of pdf/docx/csv/xlsx/pptx/txt/images
  language.py    — detects English / Hindi / Tamil / Telugu / Kannada / Malayalam
  classifier.py  — hybrid keyword + optional zero-shot classification
  translate.py   — shared "translate anything to English" helper
  llm.py         — unified Anthropic / OpenAI / Grok(xAI) client, all optional
  summarizer.py  — always-English summary (LLM or offline extractive)
  chat.py        — RAG-style "chat with your document" (NotebookLM-style)
  insights.py    — reading time, pages, readability, keywords, duplicates
  storage.py     — real save-to-disk + zip export (not simulated)

LLM keys (Anthropic / OpenAI / Grok) are configured only via a local
.env file (see .env.example) — never typed into the app itself, so
nothing sensitive ever ends up on screen or in a screenshot.
"""
import streamlit as st
from pathlib import Path

from config import CATEGORIES, SUPPORTED_LANGUAGES, DEFAULT_OUTPUT_DIR, MAX_FILE_MB
from modules.extraction import extract_text, get_extension
from modules.classifier import classify_document
from modules.language import language_label
from modules.summarizer import summarize
from modules.chat import DocumentChatEngine
from modules.insights import build_insight_card, find_duplicates
from modules.storage import organize_to_disk, build_zip
from modules.utils import format_size, file_hash

st.set_page_config(page_title="DocClassifier", page_icon="📂", layout="wide")

# Hide Streamlit's default chrome (hamburger menu / "Deploy" button) so
# the app reads as a standalone product rather than a Streamlit demo.
st.markdown(
    """
    <style>
    #MainMenu {visibility: hidden;}
    .stDeployButton {display: none;}
    div[data-testid="stToolbar"] {visibility: hidden; height: 0; position: fixed;}
    div[data-testid="stDecoration"] {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ───────────────────────── session state ─────────────────────────
if "documents" not in st.session_state:
    st.session_state.documents = {}       # filename -> {bytes, text, result, insight}
if "chat_engines" not in st.session_state:
    st.session_state.chat_engines = {}    # filename -> DocumentChatEngine
if "chat_history" not in st.session_state:
    st.session_state.chat_history = {}    # filename -> [(role, msg), ...]

# ───────────────────────── sidebar ─────────────────────────
mode = "hybrid"  # instant, 100% offline hybrid ML + keyword classification

with st.sidebar:
    st.markdown("## 📂 DocClassifier")

    st.markdown("### 🌐 Supported languages")
    st.caption(", ".join(SUPPORTED_LANGUAGES.values()))

    st.markdown("### 💾 Save location")
    output_dir = st.text_input("Folder on this computer", value=DEFAULT_OUTPUT_DIR)
    output_dir = output_dir.strip() or DEFAULT_OUTPUT_DIR

st.title("📂 DocClassifier")
st.caption(
    "Upload documents → auto-detect the topic & language → chat about them in "
    "plain English → save neatly organized files to your computer."
)

tab_upload, tab_chat, tab_insights, tab_save = st.tabs(
    ["📤 Upload & Classify", "💬 Chat with a Document", "📊 Insights", "📁 Save to Computer"]
)

# ───────────────────────── Tab 1: Upload & Classify ─────────────────────────
with tab_upload:
    uploaded = st.file_uploader(
        "Drop files here (pdf, docx, txt, md, csv, xlsx, pptx, png, jpg, jpeg)",
        accept_multiple_files=True,
        type=["pdf", "docx", "txt", "md", "csv", "xlsx", "xls", "pptx",
              "png", "jpg", "jpeg"],
    )

    if uploaded:
        for f in uploaded:
            if f.name in st.session_state.documents:
                continue
            data = f.getvalue()
            if len(data) > MAX_FILE_MB * 1024 * 1024:
                st.warning(f"⚠️ {f.name} exceeds {MAX_FILE_MB}MB and was skipped.")
                continue
            st.session_state.documents[f.name] = {"bytes": data, "text": None, "result": None, "insight": None}

    if st.session_state.documents:
        st.write(f"**{len(st.session_state.documents)} file(s) queued**")

        col_a, col_b = st.columns([1, 1])
        with col_a:
            run = st.button("🚀 Classify all", type="primary", use_container_width=True)
        with col_b:
            if st.button("🗑️ Clear all", use_container_width=True):
                st.session_state.documents = {}
                st.session_state.chat_engines = {}
                st.rerun()

        if run:
            progress = st.progress(0, text="Starting...")
            names = list(st.session_state.documents.keys())
            resolved_out = str(Path(output_dir).expanduser().resolve())
            newly_saved = 0
            already_saved = 0

            for i, name in enumerate(names):
                doc = st.session_state.documents[name]
                progress.progress((i) / len(names), text=f"Reading {name}...")
                if doc["text"] is None:
                    doc["text"] = extract_text(name, doc["bytes"])
                progress.progress((i + 0.5) / len(names), text=f"Classifying {name}...")
                doc["result"] = classify_document(doc["text"], mode=mode)
                doc["insight"] = build_insight_card(doc["text"])

                # Auto-save ONCE per unique document (SHA-256 deduplicated on disk)
                cat = doc["result"]["category"]
                digest = file_hash(doc["bytes"])
                prev_path = doc.get("saved_path")
                if (
                    doc.get("saved_hash") == digest
                    and doc.get("saved_category") == cat
                    and doc.get("saved_root") == resolved_out
                    and prev_path
                    and Path(prev_path).exists()
                ):
                    already_saved += 1
                else:
                    written = organize_to_disk({cat: [(name, doc["bytes"])]}, output_dir)
                    if cat in written and written[cat]["files"]:
                        doc["saved_path"] = written[cat]["files"][0]
                        doc["saved_hash"] = digest
                        doc["saved_category"] = cat
                        doc["saved_root"] = resolved_out
                        newly_saved += len(written[cat]["saved"])
                        already_saved += len(written[cat]["skipped"])

                progress.progress((i + 1) / len(names), text=f"Done: {name}")
            progress.empty()
            if newly_saved and already_saved:
                st.success(
                    f"✨ Classification complete — saved {newly_saved} new file(s) "
                    f"({already_saved} already saved, no duplicates created)."
                )
            elif newly_saved:
                st.success(
                    f"✨ Classification complete — saved {newly_saved} unique file(s) to your computer."
                )
            else:
                st.success(
                    f"✨ Classification complete — all {already_saved} file(s) were already "
                    "saved on your computer (no duplicates created)."
                )

        # duplicate detection across the batch
        dupes = find_duplicates([(n, d["bytes"]) for n, d in st.session_state.documents.items()])
        if dupes:
            for _, names in dupes.items():
                st.warning(f"🔁 Duplicate content detected: {', '.join(names)}")

        st.markdown("### Results")
        for name, doc in st.session_state.documents.items():
            ext = get_extension(name).upper()
            with st.container(border=True):
                cols = st.columns([3, 2, 2, 1])
                cols[0].markdown(f"**{name}**  \n`{ext}` · {format_size(len(doc['bytes']))}")
                if doc["result"]:
                    cat = doc["result"]["category"]
                    meta = CATEGORIES[cat]
                    conf = doc["result"]["confidence"] * 100
                    lang = language_label(doc["result"]["language"])
                    is_multi = doc["result"].get("is_multi_field", False)

                    label_line = f"{meta['icon']} **{meta['label']}**"
                    if is_multi:
                        multi_cats = doc["result"].get("multi_field_categories", [])
                        if len(multi_cats) >= 2:
                            cat_names = [CATEGORIES[c]["label"] for c in multi_cats if c in CATEGORIES]
                            label_line += f"  \n🔀 *Multi-field ({' & '.join(cat_names)})*"
                        else:
                            label_line += "  \n🔀 *Multi-field document*"
                    elif cat != "general":
                        label_line += f"  \n{conf:.0f}% confidence"

                    cols[1].markdown(label_line)

                    if "saved_path" in doc and doc["saved_path"]:
                        cols[2].markdown(f"🌐 Language: **{lang}**\n\n💾 Saved to: `{doc['saved_path']}`")
                    else:
                        cols[2].markdown(f"🌐 Language: **{lang}**")
                else:
                    cols[1].markdown("⏳ _Pending classification_")
                cols[3].button("✕", key=f"rm_{name}", on_click=lambda n=name: st.session_state.documents.pop(n, None))

# ───────────────────────── Tab 2: Chat with a Document ─────────────────────────
with tab_chat:
    classified_docs = {n: d for n, d in st.session_state.documents.items() if d["text"]}
    if not classified_docs:
        st.info("Upload and classify a document first (see the first tab), then come back here to chat with it.")
    else:
        doc_name = st.selectbox("Choose a document to chat with", list(classified_docs.keys()))
        doc = classified_docs[doc_name]

        if doc["result"]:
            meta = CATEGORIES[doc["result"]["category"]]
            st.caption(f"{meta['icon']} Classified as **{meta['label']}** · "
                       f"{language_label(doc['result']['language'])} document")

        with st.expander("📝 Summary (always in English)", expanded=True):
            if st.button("Generate summary", key=f"sum_{doc_name}"):
                with st.spinner("Summarizing..."):
                    result = summarize(doc["text"])
                st.session_state[f"summary_{doc_name}"] = result
            summary_result = st.session_state.get(f"summary_{doc_name}")
            if summary_result:
                st.write(summary_result["summary"])

        if doc_name not in st.session_state.chat_engines:
            with st.spinner("Indexing document for chat..."):
                st.session_state.chat_engines[doc_name] = DocumentChatEngine(doc_name, doc["text"])
        engine = st.session_state.chat_engines[doc_name]

        history = st.session_state.chat_history.setdefault(doc_name, [])
        for role, msg in history:
            with st.chat_message(role):
                st.write(msg)

        question = st.chat_input("Ask anything about this document...")
        if question:
            history.append(("user", question))
            with st.chat_message("user"):
                st.write(question)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    result = engine.answer(question)
                st.write(result["answer"])
                with st.expander("📄 Source excerpts used"):
                    for src in result["sources"]:
                        st.caption(src[:400] + ("..." if len(src) > 400 else ""))
            history.append(("assistant", result["answer"]))

# ───────────────────────── Tab 3: Insights ─────────────────────────
with tab_insights:
    docs_with_insight = {n: d for n, d in st.session_state.documents.items() if d["insight"]}
    if not docs_with_insight:
        st.info("Classify some documents first to see insight cards here.")
    else:
        cols = st.columns(2)
        for i, (name, doc) in enumerate(docs_with_insight.items()):
            insight = doc["insight"]
            result = doc["result"]
            with cols[i % 2]:
                with st.container(border=True):
                    st.markdown(f"#### {name}")
                    if result:
                        meta = CATEGORIES[result["category"]]
                        st.markdown(f"{meta['icon']} **{meta['label']}** · {result['confidence'] * 100:.0f}% confidence")

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Words", insight["word_count"])
                    m2.metric("Reading time", f"{insight['reading_time_min']} min")
                    m3.metric("Est. pages", insight["estimated_pages"])

                    st.caption(f"🌐 Language: {insight['language_label']}  ·  📖 {insight['complexity']}")

                    if insight["top_keywords"]:
                        st.write("**Top keywords:** " + ", ".join(insight["top_keywords"]))
                    else:
                        st.write("No dominant keywords found.")

        st.divider()
        st.markdown("### 📊 Documents by Category")
        st.caption(
            "This shows how many of your uploaded files fall into each topic — "
            "handy for spotting which subject dominates your batch, or whether "
            "a topic needs its own dedicated folder when you save."
        )

        counts = {}
        for doc in st.session_state.documents.values():
            if doc["result"]:
                counts[doc["result"]["category"]] = counts.get(doc["result"]["category"], 0) + 1

        if counts:
            import pandas as pd
            import altair as alt

            total = sum(counts.values())
            rows = [
                {
                    "Category": f"{CATEGORIES[c]['icon']} {CATEGORIES[c]['label']}",
                    "Files": n,
                    "Share of files (%)": round(n / total * 100),
                }
                for c, n in counts.items()
            ]
            df = pd.DataFrame(rows)

            bars = alt.Chart(df).mark_bar().encode(
                x=alt.X("Category:N", sort="-y", title="Document topic"),
                y=alt.Y("Files:Q", title="Number of files"),
                color=alt.Color("Category:N", legend=None),
                tooltip=["Category", "Files", "Share of files (%)"],
            )
            labels = bars.mark_text(dy=-8, fontSize=14).encode(text="Files:Q")
            st.altair_chart((bars + labels).properties(height=320), use_container_width=True)

            st.dataframe(df, hide_index=True, use_container_width=True)

            top_cat = max(counts, key=counts.get)
            top_meta = CATEGORIES[top_cat]
            top_pct = round(counts[top_cat] / total * 100)
            st.info(
                f"**{top_meta['icon']} {top_meta['label']}** is your most common topic — "
                f"{counts[top_cat]} of {total} file(s) ({top_pct}%). If you have a lot of "
                f"files in one category, it may be worth splitting that folder further "
                f"once you save your files."
            )

# ───────────────────────── Tab 4: Save to Computer ─────────────────────────
with tab_save:
    classified = {n: d for n, d in st.session_state.documents.items() if d["result"]}
    if not classified:
        st.info("Classify at least one document before saving.")
    else:
        files_by_category: dict[str, list[tuple[str, bytes]]] = {}
        for name, doc in classified.items():
            cat = doc["result"]["category"]
            files_by_category.setdefault(cat, []).append((name, doc["bytes"]))

        st.markdown("### Preview")
        for cat, files in files_by_category.items():
            meta = CATEGORIES[cat]
            st.write(f"{meta['icon']} **{meta['label']}** — {len(files)} file(s): "
                     + ", ".join(f[0] for f in files))

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Option A — Write directly to a folder on this computer")
            resolved_out = str(Path(output_dir).expanduser().resolve())
            all_saved_here = all(
                doc.get("saved_root") == resolved_out
                and doc.get("saved_category") == doc["result"]["category"]
                and doc.get("saved_path")
                and Path(doc["saved_path"]).exists()
                for doc in classified.values()
            )
            st.info(f"📍 Target:\n\n`{resolved_out}`")
            if all_saved_here:
                st.success(
                    f"✅ All {len(classified)} classified file(s) are already saved once "
                    "in this folder — no extra copy will be created."
                )
            if st.button("💾 Save to folder", type="primary", use_container_width=True):
                written = organize_to_disk(files_by_category, output_dir)
                first_folder = next(iter(written.values()))["folder"]
                saved_root = str(Path(first_folder).parent)
                total_saved = sum(len(info["saved"]) for info in written.values())
                total_skipped = sum(len(info["skipped"]) for info in written.values())

                # Sync session-state save metadata with resolved paths
                for cat, files in files_by_category.items():
                    for (fname, fbytes), fpath in zip(files, written[cat]["files"]):
                        if fname in st.session_state.documents:
                            d = st.session_state.documents[fname]
                            d["saved_path"] = fpath
                            d["saved_hash"] = file_hash(fbytes)
                            d["saved_category"] = cat
                            d["saved_root"] = saved_root

                if total_saved == 0:
                    st.info(
                        f"ℹ️ All {total_skipped} file(s) already exist at:\n\n`{saved_root}`\n\n"
                        "No duplicate copies were created."
                    )
                else:
                    msg = f"✅ Saved {total_saved} new file(s) to:\n\n`{saved_root}`"
                    if total_skipped:
                        msg += f"\n\n({total_skipped} file(s) already existed and were not duplicated.)"
                    st.success(msg)
                for cat, info in written.items():
                    meta = CATEGORIES[cat]
                    parts = []
                    if info["saved"]:
                        parts.append(f"{len(info['saved'])} saved")
                    if info["skipped"]:
                        parts.append(f"{len(info['skipped'])} already saved")
                    st.write(f"- {meta['icon']} **{meta['label']}** → `{info['folder']}` ({', '.join(parts)})")

        with col2:
            st.markdown("#### Option B — Download as an organized ZIP")
            st.caption("Works even if this app is hosted remotely.")
            zip_bytes = build_zip(files_by_category)
            st.download_button(
                "⬇️ Download organized .zip",
                data=zip_bytes,
                file_name="DocClassifier_Organized.zip",
                mime="application/zip",
                use_container_width=True,
            )
