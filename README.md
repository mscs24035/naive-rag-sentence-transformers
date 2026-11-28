# Naive Dense-Vector RAG

This repository demonstrates a naive Retrieval-Augmented Generation pipeline using dense semantic embeddings.

## Approach

1. Extract text from the PDF document.
2. Split text into overlapping word-based chunks.
3. Encode every chunk with `sentence-transformers/all-MiniLM-L6-v2`.
4. Normalize embeddings and store them in memory.
5. Encode the user question with the same embedding model.
6. Retrieve the highest cosine-similarity chunks.
7. Pass the retrieved evidence to Ollama `llama3.2:3b`.
8. Return the answer with source page references.

If Ollama is unavailable, the application returns an extractive evidence summary instead of failing.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For Ollama generation:

```powershell
ollama pull llama3.2:3b
```

Place `RAG_and_Power_BI_Assignment.pdf` in the parent directory, or change the PDF path in `app.py`.

## Run

```powershell
python app.py
```

## Project Structure

- `rag_engine.py`: PDF extraction, chunking, embedding, retrieval, and generation.
- `app.py`: interactive command-line interface.
- `requirements.txt`: Python dependencies.

## Evaluation

Test the system with:

- "What are the mandatory Power BI features?"
- "How many RAG implementations are required?"
- "What must the README contain?"
