"""Ask a few questions end-to-end (retrieval + Gemini) and print the answers."""
import os
from dotenv import load_dotenv
import rag

load_dotenv(rag.BASE / ".env")
index, chunks = rag.load_index()
for q in ["Why did TrOCR perform better than the CNN-BiLSTM-CTC baseline?",
          "TrOCR niyə CNN-BiLSTM-dən daha yaxşı nəticə verdi?",
          "Warum schnitt TrOCR besser ab als die CNN-BiLSTM-CTC-Baseline?"]:
    hits = rag.retrieve(q, index, chunks, k=4)
    print("\nQ:", q, "| pages:", [h["page"] for h in hits])
    print("A:", rag.generate_answer(q, hits, os.environ["GEMINI_API_KEY"],
                                    os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")))
