# AskASU

A Streamlit chat assistant that answers student questions about Applied
Science University (ASU, Bahrain) using retrieval-augmented generation over
the Student Handbook, degree program documents, and the academic calendar.

## How it works

- `data/pdfs/` holds the source documents (Student Handbook, Bachelor/Master
  Computer Science, Management Information Systems, Academic Calendar).
- `extract.py` pulls text out of each PDF (OCR fallback via Tesseract for any
  page that doesn't extract cleanly) into `data/extracted/`.
- `build_chunks.py` splits that text into overlapping ~1200-character chunks
  (`data/chunks/chunks.jsonl`).
- `embed_chunks.py` embeds every chunk with a local sentence-transformers
  model (via `fastembed`, no API key needed) into
  `data/vector_store/embeddings.npy` + `metadata.jsonl`.
- `retrieve.py` combines exact course-code matching with cosine-similarity
  semantic search over those embeddings at query time.
- `chat.py` builds a context block from the retrieved chunks and asks a
  Groq-hosted LLM to answer using only that context, citing sources.
- `app.py` is the Streamlit chat UI.

The chunks/embeddings are already built and committed, so running the app
doesn't require re-running the extract/build/embed steps - only needed again
if you add or change a source document.

## Running locally

```bash
pip install -r requirements.txt
```

Create a `.env` file in this folder:

```
GROQ_API_KEY=your_key_here
```

Then:

```bash
streamlit run app.py
```

## Deploying on Streamlit Community Cloud

Point a new app at this repo with main file `app.py`, then add
`GROQ_API_KEY` under the app's Secrets (Advanced settings) in this format:

```toml
GROQ_API_KEY = "your_key_here"
```

## Adding a new document

1. Drop the PDF into `data/pdfs/`.
2. `python extract.py`
3. `python build_chunks.py`
4. `python embed_chunks.py`
5. Commit the updated `data/extracted/`, `data/chunks/`, and
   `data/vector_store/` files along with the new PDF.
