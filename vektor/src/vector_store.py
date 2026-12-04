"""Vector store indexing and semantic search using ChromaDB and Gemini embeddings."""

from pathlib import Path
from typing import List, Tuple
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src.config import CHROMA_DIR, DEFAULT_EMBEDDING_MODEL, load_api_key
from src.document_loader import load_document, split_documents


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Return the Gemini embedding model."""
    load_api_key()
    return GoogleGenerativeAIEmbeddings(model=DEFAULT_EMBEDDING_MODEL)


def get_vector_store(collection_name: str = "vektor_docs") -> Chroma:
    """Connect to the persistent ChromaDB vector store."""
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
    )


def index_document(
    file_path: str | Path,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> int:
    """Load, split, embed, and store a document in ChromaDB without duplicates."""
    raw_docs = load_document(file_path)
    chunks = split_documents(raw_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        return 0

    ids = [
        f"{c.metadata['source']}:p{c.metadata['page']}:c{c.metadata['chunk_id']}"
        for c in chunks
    ]

    vector_store = get_vector_store()
    vector_store.add_documents(documents=chunks, ids=ids)
    return len(chunks)


def search_documents(query: str, k: int = 3) -> List[Tuple[Document, float]]:
    """Search ChromaDB by meaning and return (Document, distance_score) pairs."""
    if not query.strip():
        return []
    vector_store = get_vector_store()
    return vector_store.similarity_search_with_score(query, k=k)
