# Thesis RAG Assistant

A small, fully working **Retrieval-Augmented Generation (RAG)** demo: ask questions about my master thesis
(*Handwritten Text Recognition for Azerbaijani with TrOCR*) and get answers **grounded in the PDF, with page citations**.

## How it works

```
PDF ──► text per page ──► chunks (800 chars, 150 overlap)
                                  │
                                  ▼
             Sentence Transformers (paraphrase-multilingual-MiniLM-L12-v2) → embeddings
                                  │
                                  ▼
                       FAISS index (cosine similarity)
                                  │
 question ──► embedding ──► top-k most similar chunks
                                  │
                                  ▼
       Gemini: "answer ONLY from these sources, cite [n], else say I don't know"
                                  │
                                  ▼
                 Answer + source passages (file, page, similarity)
```

| File | What it does |
|---|---|
| `rag.py` | The whole pipeline: load → chunk → embed → index → retrieve → generate |
| `app.py` | Streamlit web UI |
| `build_index.py` | Builds the FAISS index from every PDF in `data/` |
| `data/` | Put any PDFs here, then rebuild the index |

## Run it (Windows)

1. Double-click **`setup.bat`** once (creates `.venv`, installs packages, builds the index).
2. Get a free Gemini API key at https://aistudio.google.com/apikey and paste it into **`.env`** (`GEMINI_API_KEY=...`).
3. Double-click **`run.bat`** → the app opens in the browser.

Without a key the app still works in **retrieval-only mode** (it shows the most relevant passages).

## Design choices

- **Local embeddings + FAISS** – free, fast, and the documents never leave the machine for search.
- **Strict prompt** – answer only from the context, cite sources, say "I don't know" otherwise → hallucination control.
- **Low temperature (0.2)** – factual, stable answers.
- **Sources shown** – every answer can be checked against the original page.

## Next steps (how I would extend it)

- Hybrid search (BM25 keyword + vectors) for exact terms like "§ 19 UStG".
- Re-ranking of the top-k chunks with a cross-encoder.
- OCR step (e.g. TrOCR / Tesseract) for scanned documents before indexing.
- Evaluation set of real questions → retrieval hit rate + answer faithfulness (e.g. RAGAS).
- EU-hosted LLM and access control for sensitive client data (GDPR).

## Windows note
Windows *Smart App Control* blocks the optional `kernels` package that new `transformers` versions install.
`setup.bat` uninstalls it and `rag.py` sets `USE_HUB_KERNELS=0`, so the embedding model loads normally.
