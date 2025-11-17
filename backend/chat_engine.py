# chat_engine.py
from typing import Dict, List
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI
import os
from dotenv import load_dotenv
load_dotenv()
# ===== Setup =====
EMBED_MODEL = "text-embedding-3-small"    # or deepseek embedding model when they release one
MODEL = "deepseek-chat"

client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")

chroma = chromadb.Client()

collection = chroma.get_or_create_collection(
    name="doc_chunks",
    embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
)



# =========================
# 1. Chunking
# =========================
def chunk_text(text: str, max_chars: int = 4000) -> List[str]:
    """
    Simple character-based chunking.
    max_chars=4000 is good for DeepSeek (64k tokens context).
    """
    return [text[i:i+max_chars] for i in range(0, len(text), max_chars)]


# =========================
# 2. Store document in vector DB
# =========================
def index_document(document_id: str, text: str):
    """
    Splits a document into chunks + embeddings, stores them in Chroma.
    """
    chunks = chunk_text(text)
    ids = [f"{document_id}_{i}" for i in range(len(chunks))]

    collection.add(
        documents=chunks,
        ids=ids,
        metadatas=[{"document_id": document_id, "chunk_id": i} for i in range(len(chunks))]
    )
    return len(chunks)


# =========================
# 3. Retrieve relevant chunks
# =========================
def retrieve_context(query: str, top_k: int = 5) -> str:
    """
    Vector search: returns the most relevant chunks for the question.
    """
    results = collection.query(query_texts=[query], n_results=top_k)
    documents = results["documents"][0]
    return "\n\n".join(documents)


# =========================
# 4. Chat generation with DeepSeek
# =========================
def chat_about_document(question: str, document_id: str) -> str:
    """
    Retrieves relevant context and sends to DeepSeek model.
    """

    # Get top relevant chunks
    context = retrieve_context(question)

    prompt = f"""
You are an intelligent assistant. Answer the question based on the given document context.

DOCUMENT CONTEXT:
----------------
{context}

QUESTION:
{question}

Answer in a concise and accurate way.
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You answer based ONLY on the document context."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0
    )

    return response.choices[0].message.content

