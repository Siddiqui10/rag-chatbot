"""
AI-Powered Document Question Answering System using RAG
---------------------------------------------------------
A Streamlit application that lets a user upload one or more PDF
documents, builds a FAISS vector index over chunked document text
using Gemini embeddings, retrieves the most relevant chunks for a
user query, and generates an answer using the Gemini LLM.

Run with:  streamlit run app.py
"""

import os
import time
import numpy as np
import streamlit as st
from pypdf import PdfReader
import faiss
import google.generativeai as genai

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(page_title="RAG Document Q&A", page_icon="📄", layout="wide")

EMBEDDING_MODEL = "models/gemini-embedding-001"   # Gemini embedding model
GENERATION_MODEL = "gemini-2.0-flash"           # Gemini LLM for answer generation
CHUNK_SIZE = 1000       # characters per chunk
CHUNK_OVERLAP = 150     # overlap between consecutive chunks
TOP_K = 4               # number of chunks to retrieve per query


# --------------------------------------------------------------------------
# Step 1 & 2: PDF upload + text extraction
# --------------------------------------------------------------------------
def extract_text_from_pdfs(uploaded_files):
    """Extract text from each uploaded PDF, page by page.

    Returns a list of dicts: {"source": filename, "page": page_num, "text": text}
    """
    all_pages = []
    for uploaded_file in uploaded_files:
        reader = PdfReader(uploaded_file)
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                all_pages.append({
                    "source": uploaded_file.name,
                    "page": page_num,
                    "text": text
                })
    return all_pages


# --------------------------------------------------------------------------
# Step 3: Chunking
# --------------------------------------------------------------------------
def chunk_text(pages, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split page texts into overlapping character chunks.

    Each chunk keeps metadata about which document/page it came from,
    so we can display the source alongside retrieved results later.
    """
    chunks = []
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_str = text[start:end]
            if chunk_str.strip():
                chunks.append({
                    "text": chunk_str,
                    "source": page["source"],
                    "page": page["page"]
                })
            start += chunk_size - overlap
    return chunks


# --------------------------------------------------------------------------
# Step 4: Embedding generation (Gemini embeddings API)
# --------------------------------------------------------------------------
def embed_texts(texts, task_type="retrieval_document", batch_size=20):
    """Generate embeddings for a list of strings using Gemini.

    task_type is "retrieval_document" when embedding the corpus and
    "retrieval_query" when embedding the user's question — Gemini's
    embedding model uses this to optimize the vector space for each role.
    """
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        for text in batch:
            result = genai.embed_content(
                model=EMBEDDING_MODEL,
                content=text,
                task_type=task_type
            )
            all_embeddings.append(result["embedding"])
        time.sleep(0.1)  # gentle pacing to avoid rate limits
    return np.array(all_embeddings, dtype="float32")


# --------------------------------------------------------------------------
# Step 5: FAISS vector store
# --------------------------------------------------------------------------
def build_faiss_index(embeddings):
    """Build a FAISS index (cosine similarity via inner product on
    L2-normalized vectors) from an array of embeddings."""
    dim = embeddings.shape[1]
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


# --------------------------------------------------------------------------
# Step 6 & 7: Query embedding + semantic similarity search
# --------------------------------------------------------------------------
def retrieve_relevant_chunks(query, index, chunks, top_k=TOP_K):
    query_embedding = embed_texts([query], task_type="retrieval_query")
    faiss.normalize_L2(query_embedding)
    scores, indices = index.search(query_embedding, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        result = dict(chunks[idx])
        result["score"] = float(score)
        results.append(result)
    return results


# --------------------------------------------------------------------------
# Step 8: Answer generation using Gemini LLM
# --------------------------------------------------------------------------
def generate_answer(query, retrieved_chunks, api_key):
    context = "\n\n".join(
        f"[Source: {c['source']}, Page {c['page']}]\n{c['text']}"
        for c in retrieved_chunks
    )

    prompt = f"""You are a helpful assistant answering questions using ONLY the
context provided below, which was retrieved from the user's uploaded documents.

- Answer clearly and concisely based on the context.
- If the answer is not contained in the context, say so honestly instead of guessing.
- Mention which source/page the information came from when relevant.

Context:
{context}

Question: {query}

Answer:"""

    model = genai.GenerativeModel(GENERATION_MODEL)
    response = model.generate_content(prompt)
    return response.text


# --------------------------------------------------------------------------
# Streamlit UI
# --------------------------------------------------------------------------
def main():
    st.title("📄 AI-Powered Document Question Answering System")
    st.caption("Retrieval-Augmented Generation (RAG) over your own PDF documents, powered by Gemini + FAISS")

    # ---- Sidebar: API key + document upload ----
    with st.sidebar:
        st.header("⚙️ Setup")
        api_key = st.text_input("Gemini API Key", type="password",
                                 value=os.environ.get("GOOGLE_API_KEY", ""))

        st.header("📤 Upload Documents")
        uploaded_files = st.file_uploader(
            "Upload one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True
        )

        process_btn = st.button("Process Documents", type="primary",
                                 disabled=not (uploaded_files and api_key))

        st.divider()
        st.subheader("Settings")
        st.session_state.setdefault("top_k", TOP_K)
        st.session_state["top_k"] = st.slider("Chunks to retrieve (top-k)", 1, 10, TOP_K)

    if not api_key:
        st.info("Enter your Gemini API key in the sidebar to get started.")
        return

    genai.configure(api_key=api_key)

    # ---- Process documents into FAISS index ----
    if process_btn:
        with st.spinner("Extracting text from PDFs..."):
            pages = extract_text_from_pdfs(uploaded_files)

        if not pages:
            st.error("No extractable text was found in the uploaded PDF(s).")
            return

        with st.spinner("Splitting text into chunks..."):
            chunks = chunk_text(pages)

        with st.spinner(f"Generating embeddings for {len(chunks)} chunks..."):
            embeddings = embed_texts([c["text"] for c in chunks])

        with st.spinner("Building FAISS vector index..."):
            index = build_faiss_index(embeddings)

        st.session_state["chunks"] = chunks
        st.session_state["index"] = index
        st.session_state["doc_names"] = [f.name for f in uploaded_files]
        st.success(f"Processed {len(uploaded_files)} document(s) into {len(chunks)} chunks. Ready for questions!")

    # ---- Query interface ----
    if "index" in st.session_state:
        st.divider()
        st.subheader(f"💬 Ask a question about: {', '.join(st.session_state['doc_names'])}")

        query = st.text_input("Your question", placeholder="e.g. What is the leave policy for employees?")
        ask_btn = st.button("Get Answer")

        if ask_btn and query.strip():
            with st.spinner("Retrieving relevant chunks..."):
                retrieved = retrieve_relevant_chunks(
                    query,
                    st.session_state["index"],
                    st.session_state["chunks"],
                    top_k=st.session_state["top_k"]
                )

            with st.spinner("Generating answer with Gemini..."):
                answer = generate_answer(query, retrieved, api_key)

            st.markdown("### ✅ Answer")
            st.write(answer)

            st.markdown("### 📚 Retrieved Source Chunks")
            for i, chunk in enumerate(retrieved, start=1):
                with st.expander(f"Chunk {i} — {chunk['source']} (Page {chunk['page']}) — similarity: {chunk['score']:.3f}"):
                    st.write(chunk["text"])
    else:
        st.info("Upload PDF(s) and click **Process Documents** in the sidebar to begin.")


if __name__ == "__main__":
    main()
