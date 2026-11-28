from pathlib import Path
import json
import urllib.request

import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


def normalize_text(text: str) -> str:
    replacements = {
        "\uf0b7": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text.encode("ascii", "replace").decode("ascii")


def extract_pdf_pages(pdf_path: Path):
    reader = PdfReader(str(pdf_path))
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = normalize_text(page.extract_text() or "")
        if text.strip():
            pages.append({"source": pdf_path.name, "page": number, "text": text.strip()})
    return pages


def chunk_text(pages, chunk_words=180, overlap=30):
    chunks = []
    for page in pages:
        words = page["text"].split()
        for start in range(0, len(words), chunk_words - overlap):
            words_chunk = words[start:start + chunk_words]
            if not words_chunk:
                continue
            chunks.append({
                "source": page["source"],
                "page": page["page"],
                "text": " ".join(words_chunk),
            })
            if start + chunk_words >= len(words):
                break
    return chunks


class NaiveRAG:
    def __init__(self, pdf_path: str, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.chunks = chunk_text(extract_pdf_pages(Path(pdf_path)))
        self.model = SentenceTransformer(model_name)
        embeddings = self.model.encode(
            [chunk["text"] for chunk in self.chunks],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self.embeddings = np.asarray(embeddings, dtype=np.float32)

    def retrieve(self, query: str, top_k=4):
        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        scores = np.asarray(self.embeddings) @ np.asarray(query_embedding)
        indices = np.argsort(-scores)[:top_k]
        return [
            {
                **self.chunks[int(index)],
                "score": round(float(scores[int(index)]), 4),
            }
            for index in indices
        ]

    def generate(self, query: str, top_k=4):
        context = self.retrieve(query, top_k)
        evidence = "\n\n".join(
            f"[{item['source']}, page {item['page']}] {item['text']}"
            for item in context
        )
        prompt = (
            "Answer the question only from the evidence below. "
            "If the evidence is insufficient, say that clearly. "
            "Include source page references.\n\n"
            f"EVIDENCE:\n{evidence}\n\nQUESTION:\n{query}\n\nANSWER:"
        )
        try:
            request = urllib.request.Request(
                "http://localhost:11434/api/generate",
                data=json.dumps({
                    "model": "llama3.2:3b",
                    "prompt": prompt,
                    "stream": False,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=180) as response:
                result = json.load(response)
                return result.get("response", "").strip(), context
        except Exception:
            answer = "Based on the retrieved evidence:\n" + evidence[:1800]
            answer += "\n\nNote: Ollama is unavailable, so this is an extractive fallback."
            return answer, context
