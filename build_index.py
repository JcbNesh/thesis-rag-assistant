"""Build the FAISS index from all PDFs in the data folder."""
import rag

if __name__ == "__main__":
    print("Reading PDFs from", rag.DATA_DIR)
    n_pages, n_chunks = rag.build_index()
    print(f"Done: {n_pages} pages -> {n_chunks} chunks. Index saved in {rag.INDEX_DIR}")
