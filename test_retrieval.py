"""Quick check: does retrieval find the right passages?"""
import rag

index, chunks = rag.load_index()
for q in ["What character error rate did the final model reach?",
          "Which models were compared with TrOCR?"]:
    print("\nQ:", q)
    for h in rag.retrieve(q, index, chunks, k=3):
        print(f"  {h['score']:.2f}  p.{h['page']}  {h['text'][:140]}...")
