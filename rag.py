"""Simple RAG pipeline: PDF -> chunks -> embeddings -> FAISS -> Gemini answer."""
import json
import os
import re
from pathlib import Path

# Windows Smart App Control blocks the optional "kernels" library -> turn it off
os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

BASE = Path(__file__).parent
DATA_DIR = BASE / "data"
INDEX_DIR = BASE / "index"

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # multilingual (EN/DE/TR...), runs on CPU
CHUNK_SIZE = 800      # characters per chunk
CHUNK_OVERLAP = 150   # characters shared between neighbouring chunks

_embedder = None


# ---------- 1. Load ----------
def load_pdf(pdf: Path):
    """Read ONE PDF, page by page."""
    pages = []
    reader = PdfReader(str(pdf))
    for i, page in enumerate(reader.pages, start=1):
        text = re.sub(r"\s+", " ", page.extract_text() or "").strip()
        if text:
            pages.append({"source": pdf.name, "page": i, "text": text})
    return pages


def load_pdfs(folder: Path = DATA_DIR):
    """Read every PDF in the data folder."""
    pages = []
    for pdf in sorted(folder.glob("*.pdf")):
        pages.extend(load_pdf(pdf))
    return pages


# ---------- 2. Chunk ----------
def chunk_pages(pages, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split each page into overlapping chunks, preferably at sentence ends."""
    chunks = []
    headers = {}
    for p in pages:  # first ~400 characters of page 1 = title, author, university
        headers.setdefault(p["source"], p["text"][:400])
    for p in pages:
        text, start = p["text"], 0
        while start < len(text):
            end = min(start + size, len(text))
            if end < len(text):
                dot = text.rfind(". ", start + size // 2, end)
                if dot != -1:
                    end = dot + 1
            chunks.append({"source": p["source"], "page": p["page"],
                           "header": headers[p["source"]],
                           "text": text[start:end].strip()})
            if end >= len(text):
                break
            start = end - overlap
    return chunks


# ---------- 3. Embed ----------
def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL, model_kwargs={"use_kernels": False})
    return _embedder


def embed(texts):
    vecs = get_embedder().encode(texts, normalize_embeddings=True,
                                 show_progress_bar=False)
    return np.asarray(vecs, dtype="float32")


# ---------- 4. Index (FAISS) ----------
def build_index():
    pages = load_pdfs()
    chunks = chunk_pages(pages)
    if not chunks:
        raise RuntimeError("No text found. Put PDF files into the 'data' folder.")
    vecs = embed([c["text"] for c in chunks])
    index = faiss.IndexFlatIP(vecs.shape[1])  # inner product = cosine (vectors are normalised)
    index.add(vecs)
    save_index(index, chunks)
    return len(pages), len(chunks)


def index_exists():
    return (INDEX_DIR / "faiss.index").exists() and (INDEX_DIR / "chunks.json").exists()


def load_index():
    index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
    chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
    return index, chunks


def save_index(index, chunks):
    INDEX_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
    (INDEX_DIR / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------- 4b. Incremental indexing (add / remove ONE PDF) ----------
def _remove_source(index, chunks, name):
    """Remove all vectors + chunks that belong to one PDF."""
    ids = np.array([i for i, c in enumerate(chunks) if c["source"] == name], dtype="int64")
    if len(ids):
        index.remove_ids(ids)  # flat index keeps the order of the remaining vectors
    chunks = [c for c in chunks if c["source"] != name]
    return index, chunks


def add_pdf(pdf: Path):
    """Index ONLY this PDF and append it to the existing index."""
    index, chunks = load_index() if index_exists() else (None, [])

    # same file uploaded again -> replace the old version
    if index is not None and any(c["source"] == pdf.name for c in chunks):
        index, chunks = _remove_source(index, chunks, pdf.name)

    new_chunks = chunk_pages(load_pdf(pdf))
    if not new_chunks:
        return 0
    vecs = embed([c["text"] for c in new_chunks])  # embed only the new chunks

    if index is None:
        index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    chunks.extend(new_chunks)
    save_index(index, chunks)
    return len(new_chunks)


def remove_pdf(name: str):
    """Remove one PDF from the index without re-embedding anything."""
    if not index_exists():
        return
    index, chunks = load_index()
    index, chunks = _remove_source(index, chunks, name)
    save_index(index, chunks)


# ---------- 5. Retrieve ----------
def retrieve(question, index, chunks, k=4):
    scores, ids = index.search(embed([question]), k)
    return [{**chunks[i], "score": float(s)}
            for s, i in zip(scores[0], ids[0]) if i != -1]


# ---------- 6. Generate (Gemini) ----------
PROMPT = """You are a helpful assistant that answers questions about the documents in the context.
Rules:
- Use ONLY the information in the context. Do not use outside knowledge.
- Write the answer in your own words: explain and summarise, do not just copy sentences.
- Give a clear answer of 2-6 sentences (or short bullet points if the question asks for a list).
- After each fact, cite the passage number in brackets, e.g. [1] or [2].
- If the answer is not in the context, reply exactly: "I don't know based on the documents."
- Answer in the same language as the question.

Context:
{context}

Question: {question}
Answer:"""


def build_prompt(question, hits):
    # Document info (title page) is added once per document, so questions like
    # "who wrote it?" can be answered even if page 1 was not retrieved.
    docs = {h["source"]: h.get("header", "") for h in hits}
    doc_info = "\n".join(f"- {src}: {hdr}" for src, hdr in docs.items())
    passages = "\n\n".join(
        f"[{n}] (source: {h['source']}, page {h['page']})\n{h['text']}"
        for n, h in enumerate(hits, start=1))
    context = f"Document info (title page):\n{doc_info}\n\nPassages:\n{passages}"
    return PROMPT.format(context=context, question=question)


def generate_answer(question, hits, api_key, model="gemini-3.5-flash-lite"):
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key.strip())
    response = client.models.generate_content(
        model=model,
        contents=build_prompt(question, hits),
        config=types.GenerateContentConfig(temperature=0.2),
    )
    return response.text


# ---------- 6b. Generate (Groq, free OpenAI-compatible API) ----------
GROQ_BASE = "https://api.groq.com/openai/v1"


def pick_groq_model(api_key):
    """Pick a good chat model from the models this key can use."""
    import requests
    r = requests.get(f"{GROQ_BASE}/models",
                     headers={"Authorization": f"Bearer {api_key}"}, timeout=20)
    r.raise_for_status()
    ids = [m["id"] for m in r.json().get("data", [])]
    ids = [i for i in ids if not any(x in i for x in ("whisper", "guard", "tts", "embed"))]
    for pref in ("70b", "gpt-oss-120b", "llama", ""):
        for i in ids:
            if pref in i:
                return i
    raise RuntimeError("No chat model available for this Groq key.")


def generate_answer_groq(question, hits, api_key, model=""):
    import requests
    model = model or pick_groq_model(api_key)
    r = requests.post(
        f"{GROQ_BASE}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": model, "temperature": 0.2,
              "messages": [{"role": "user", "content": build_prompt(question, hits)}]},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"], model
