# AI-Powered Document Question Answering System (RAG)

A Retrieval-Augmented Generation (RAG) application built with **Streamlit**,
**FAISS**, and the **Gemini** LLM/embedding models. Upload one or more PDF
documents, ask natural-language questions, and get answers grounded in your
own documents — along with the exact source chunks used.

## How it works (RAG pipeline)

1. **Upload** — user uploads one or more PDF files via the sidebar.
2. **Extract** — text is extracted from every page using `pypdf`.
3. **Chunk** — page text is split into overlapping ~1000-character chunks
   (150-character overlap) so context isn't lost at chunk boundaries.
4. **Embed** — each chunk is converted into a vector using Gemini's
   `text-embedding-004` model.
5. **Store** — embeddings are L2-normalized and stored in a FAISS
   `IndexFlatIP` index (inner product on normalized vectors = cosine similarity).
6. **Query** — the user's question is embedded the same way.
7. **Retrieve** — FAISS returns the top-k most semantically similar chunks.
8. **Generate** — the retrieved chunks are inserted into a prompt and sent
   to `gemini-2.0-flash`, which generates a grounded answer.
9. **Display** — the answer and the retrieved source chunks (with document
   name, page number, and similarity score) are shown in the UI.

## Setup

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501`.

## Getting a Gemini API key

1. Go to https://aistudio.google.com/apikey
2. Create a new API key (free tier available).
3. Paste it into the "Gemini API Key" field in the app's sidebar, or set it
   as an environment variable before launching:
   ```bash
   export GOOGLE_API_KEY="your-key-here"   # Windows: set GOOGLE_API_KEY=your-key-here
   ```

## Usage

1. Enter your Gemini API key in the sidebar.
2. Upload one or more PDF files.
3. Click **Process Documents** — this runs steps 2–5 of the pipeline above.
4. Type a question in natural language and click **Get Answer**.
5. Review the generated answer and expand the "Retrieved Source Chunks"
   section to see exactly which parts of the document(s) informed it.

## Project structure

```
rag_project/
├── app.py              # Main Streamlit application (full RAG pipeline)
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

## Notes for the project report

- **Chunking strategy**: fixed-size character chunking with overlap was
  chosen for simplicity and reproducibility; this could be swapped for
  sentence- or paragraph-aware chunking (e.g. LangChain's
  `RecursiveCharacterTextSplitter`) for better semantic boundaries.
- **Vector store**: FAISS `IndexFlatIP` performs an exact (brute-force)
  nearest-neighbor search, which is appropriate for small-to-medium
  document collections. For very large corpora, an approximate index
  (e.g. `IndexIVFFlat` or HNSW) would be more scalable.
- **Similarity metric**: cosine similarity, implemented as inner product
  over L2-normalized vectors.
- **LLM**: Gemini 2.0 Flash was used for answer generation due to its
  speed and generous free-tier quota, suitable for a classroom project.
