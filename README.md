# Codebase Intelligence

AI-powered tool to ask natural language questions about any GitHub repository.

## Stack

- **Gemini 1.5 Flash** — answer generation
- **text-embedding-004** — code embeddings
- **ChromaDB** — local vector store
- **Streamlit** — UI

## Setup

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your Gemini API key:

```
GEMINI_API_KEY=AIza...
```

## Run

```bash
streamlit run app.py
```

## Usage

1. Paste a GitHub repo URL in the sidebar (e.g. `https://github.com/tiangolo/fastapi`)
2. Click **Index Repository** — files are cloned, chunked, embedded, and stored locally
3. Ask questions in the chat:
   - *"What does this project do?"*
   - *"Where is authentication handled?"*
   - *"How does the routing work?"*
   - *"Which files handle database operations?"*

Re-indexing is skipped automatically if the repo was already indexed. Use **Force re-index** to refresh.

## Project Structure

```
├── app.py               # Streamlit UI
├── requirements.txt
├── .env.example
└── src/
    ├── ingestion.py     # Clone repo & scan files
    ├── processing.py    # Chunk files & Gemini embeddings
    ├── indexing.py      # ChromaDB vector store
    ├── query.py         # Retrieve relevant chunks
    └── generation.py    # Gemini answer generation
```
