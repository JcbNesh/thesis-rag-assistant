"""Streamlit UI for the RAG demo. Run with:  streamlit run app.py
API keys are read ONLY from the .env file (never typed or shown in the UI)."""
import os

import streamlit as st
from dotenv import load_dotenv

import rag

load_dotenv(rag.BASE / ".env")
GEMINI_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GROQ_KEY = os.getenv("GROQ_API_KEY", "").strip()

st.set_page_config(page_title="Document RAG Assistant", page_icon="📄")
st.title("📄 Document RAG Assistant")
st.caption("PDF → chunks → embeddings (Sentence Transformers) → FAISS → LLM answer with sources")


@st.cache_resource(show_spinner="Loading index...")
def get_index():
    if not rag.index_exists():
        rag.build_index()
    rag.get_embedder()  # load the embedding model once
    return rag.load_index()


def rebuild():
    get_index.clear()
    if not any(rag.DATA_DIR.glob("*.pdf")):  # nothing left -> drop the old index
        for f in rag.INDEX_DIR.glob("*"):
            f.unlink()
        return
    with st.spinner("Reading PDFs and rebuilding the FAISS index..."):
        n_pages, n_chunks = rag.build_index()
    st.success(f"Indexed {n_pages} pages → {n_chunks} chunks")


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Settings")

    providers = [p for p, key in (("Gemini", GEMINI_KEY), ("Groq", GROQ_KEY)) if key]
    if providers:
        provider = st.radio("LLM provider", providers)
        if provider == "Gemini":
            api_key, model = GEMINI_KEY, os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        else:
            api_key, model = GROQ_KEY, os.getenv("GROQ_MODEL", "")
        st.caption(f"✅ API key loaded from .env · model: {model or 'auto'}")
    else:
        provider, api_key, model = None, "", ""
        st.warning("No API key in .env → retrieval-only mode.")

    k = st.slider("Chunks to retrieve (top-k)", 1, 8, 4)

    st.divider()
    st.subheader("Documents")

    uploads = st.file_uploader("Add PDF files", type="pdf", accept_multiple_files=True)
    if uploads and st.button("Add to knowledge base"):
        for f in uploads:
            path = rag.DATA_DIR / f.name
            path.write_bytes(f.getbuffer())
            with st.spinner(f"Indexing {f.name}..."):
                n = rag.add_pdf(path)  # only this PDF is embedded
            st.success(f"{f.name}: {n} chunks added")
        get_index.clear()

    for pdf in sorted(rag.DATA_DIR.glob("*.pdf")):
        col1, col2 = st.columns([5, 1])
        col1.write(f"• {pdf.name}")
        if col2.button("🗑️", key=f"del_{pdf.name}", help="Remove this document"):
            pdf.unlink()
            rag.remove_pdf(pdf.name)  # no re-embedding
            get_index.clear()
            st.rerun()

    if st.button("Rebuild index", help="Full rebuild: only needed after changing chunk size or embedding model"):
        rebuild()

# ---------------- Main ----------------
if not any(rag.DATA_DIR.glob("*.pdf")):
    st.info("Add at least one PDF in the sidebar to start.")
    st.stop()

index, chunks = get_index()
st.write(f"Index ready: **{len(chunks)} chunks** from {len({c['source'] for c in chunks})} document(s).")

with st.expander("Example questions"):
    st.markdown(
        "- Summarize the thesis in 3 bullet points.\n"
        "- Why did TrOCR perform better than the CNN-BiLSTM-CTC baseline?\n"
        "- Was war die finale Character Error Rate?\n"
        "- Who won the 2022 World Cup?  ← not in the documents, should say *I don't know*"
    )

question = st.text_input("Ask a question about the documents")

if question:
    hits = rag.retrieve(question, index, chunks, k=k)

    if api_key:
        with st.spinner(f"Generating answer with {provider}..."):
            try:
                if provider == "Gemini":
                    answer, used = rag.generate_answer(question, hits, api_key, model), model
                else:
                    answer, used = rag.generate_answer_groq(question, hits, api_key, model)
                st.subheader("Answer")
                st.markdown(answer)
                st.caption(f"Model: {used}")
            except Exception as e:
                st.error(f"LLM error: {e}")

    st.subheader("Sources")
    for n, h in enumerate(hits, start=1):
        with st.expander(f"[{n}] {h['source']} – page {h['page']} (similarity {h['score']:.2f})"):
            st.write(h["text"])
