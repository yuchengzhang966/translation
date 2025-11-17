# rag_engine.py
"""
RAG engine for document chat using ChromaDB + DeepSeek.

Features:
- Persistent ChromaDB store (documents survive server restarts)
- Chunking with overlap
- Per-document retrieval (filter by doc_id)
- Chat over a single document using DeepSeek

Environment variables:
- CHROMA_DB_PATH: directory for Chroma files (default: ./chroma_db)
- OPENAI_API_KEY: if set, use OpenAI embeddings; otherwise fallback to local embeddings
- EMBED_MODEL: OpenAI embedding model name (default: text-embedding-3-large)
- DEEPSEEK_API_KEY: DeepSeek API key
- RAG_CHAT_MODEL: chat model name (default: deepseek-chat)
"""

import os
from typing import List, Dict, Any, Optional

import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()
# =========================
# 1. CONFIG
# =========================

CHROMA_PATH = os.getenv("CHROMA_DB_PATH", "chroma_db")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-large")
LLM_MODEL = os.getenv("RAG_CHAT_MODEL", "deepseek-chat")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

# =========================
# 2. EMBEDDING FUNCTION
# =========================

if OPENAI_API_KEY:
    # Paid, high-quality embeddings
    embed_fn = embedding_functions.OpenAIEmbeddingFunction(
        api_key=OPENAI_API_KEY,
        model_name=EMBED_MODEL,
    )
else:
    # Free, local embedding model (no OpenAI required)
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    embed_fn = SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

# =========================
# 3. CHROMA CLIENT & COLLECTION
# =========================

# Persistent client: data stored on disk at CHROMA_PATH
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

collection = chroma_client.get_or_create_collection(
    name="doc_chunks",
    embedding_function=embed_fn,
    metadata={"hnsw:space": "cosine"},
)

# =========================
# 4. CHUNKING
# =========================

def chunk_text(
    text: str,
    max_chars: int = 1200,
    overlap: int = 200,
) -> List[str]:
    """
    Simple character-based chunking with overlap.
    - max_chars: approx "window size"
    - overlap: how many chars to carry over between chunks
    """
    chunks: List[str] = []
    n = len(text)
    start = 0

    while start < n:
        end = min(n, start + max_chars)
        chunk = text[start:end]
        chunks.append(chunk)
        if end == n:
            break
        start = end - overlap  # move with overlap

    return chunks

# =========================
# 5. INDEXING
# =========================

def index_document(
    doc_id: int,
    text: str,
    metadata: Optional[Dict[str, Any]] = None,
    max_chars: int = 1200,
    overlap: int = 200,
) -> int:
    """
    Chunk a document and insert chunks into Chroma, tagged with doc_id.

    Returns:
        number of chunks inserted
    """
    doc_id_str = str(doc_id)
    chunks = chunk_text(text, max_chars=max_chars, overlap=overlap)

    ids = [f"{doc_id_str}_{i}" for i in range(len(chunks))]
    metadatas: List[Dict[str, Any]] = []

    for i in range(len(chunks)):
        m = {"doc_id": doc_id_str, "chunk_idx": i}
        if metadata:
            m.update(metadata)
        metadatas.append(m)

    collection.add(
        ids=ids,
        documents=chunks,
        metadatas=metadatas,
    )
    collection.add(
    ids=[f"{doc_id}_{i}" for i in range(len(chunks))],
    documents=chunks,
    metadatas=[{"doc_id": doc_id, "chunk_index": i} for i in range(len(chunks))]
)

    return len(chunks)


def delete_document(doc_id: int) -> None:
    """
    Delete all chunks belonging to a document from Chroma.
    """
    doc_id_str = str(doc_id)
    collection.delete(where={"doc_id": doc_id_str})

# =========================
# 6. RETRIEVAL
# =========================

def retrieve_relevant_chunks(
    doc_id: int,
    query: str,
    k: int = 6,
) -> List[Dict[str, Any]]:
    """
    Retrieve top-k relevant chunks for a given doc_id and query.
    """
    doc_id_str = str(doc_id)

    result = collection.query(
        query_texts=[query],
        n_results=k,
        where={"doc_id": doc_id_str},
    )

    docs = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]

    return [
        {"text": d, "metadata": m}
        for d, m in zip(docs, metadatas)
    ]

# =========================
# 7. LLM CLIENT (DEEPSEEK)
# =========================

if not DEEPSEEK_API_KEY:
    raise RuntimeError(
        "DEEPSEEK_API_KEY not set. Please add it to your environment or .env file."
    )

llm_client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com",
)

# =========================
# 8. PROMPT CONSTRUCTION
# =========================

def build_rag_prompt(
    query: str,
    context_chunks: List[Dict[str, Any]],
) -> str:
    """
    Build a single prompt string that includes retrieved context and the user question.
    """
    context_text = "\n\n---\n\n".join(
        chunk["text"] for chunk in context_chunks
    )

    prompt = (
        "You are a helpful assistant answering questions about a document.\n\n"
        "Use ONLY the information in the CONTEXT to answer.\n"
        "If the context does not contain the answer, say you don't know.\n\n"
        "CONTEXT:\n"
        f"{context_text}\n\n"
        "QUESTION:\n"
        f"{query}\n\n"
        "Answer in the same language as the question, "
        "concise but complete."
    )
    return prompt

# =========================
# 9. CHAT ENTRYPOINT
# =========================

def chat_about_document(
    query: str,
    doc_id: int,
    k: int = 6,
    temperature: float = 0.2,
) -> str:
    """
    Main entrypoint used by FastAPI:

        from rag_engine import chat_about_document

        answer = chat_about_document(query, doc_id)

    Steps:
    - Retrieve top-k chunks for this doc
    - Build a RAG prompt
    - Call DeepSeek chat API
    - Return answer text
    """
    context_chunks = retrieve_relevant_chunks(
        doc_id=doc_id,
        query=query,
        k=k,
    )

    if not context_chunks:
        return "I couldn't find any relevant information for this document."

    prompt = build_rag_prompt(query, context_chunks)

    resp = llm_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant for Q&A over user documents.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
    )

    return resp.choices[0].message.content

def get_full_document(doc_id: int) -> str:
    # Query all chunks that belong to this document
    results = collection.query(
        query_texts=["dummy"],
        where={"doc_id": doc_id},
        n_results=1000
    )

    if len(results["documents"]) == 0:
        return ""

    # results["documents"] is a list of lists → flatten
    chunks = results["documents"][0]

    # Reassemble full document
    full_text = "\n".join(chunks)
    return full_text


get_full_document(1)