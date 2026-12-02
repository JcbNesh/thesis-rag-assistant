"""Check incremental indexing: add one PDF, then remove it again."""
from pathlib import Path
import rag

extra = Path.home() / "Desktop" / "Docs" / "Reports" / "Master_Thesis.pdf"

def status(label):
    index, chunks = rag.load_index()
    print(f"{label}: {index.ntotal} vectors, {len(chunks)} chunks, docs={sorted({c['source'] for c in chunks})}")

status("Before")
print("Added", rag.add_pdf(extra), "chunks")
status("After add")
index, chunks = rag.load_index()
print("Top hit:", rag.retrieve("DialoGPT chatbot customer support", index, chunks, 1)[0]["source"])
rag.remove_pdf(extra.name)
status("After remove")
index, chunks = rag.load_index()
print("Top hit:", rag.retrieve("character error rate", index, chunks, 1)[0]["source"])
