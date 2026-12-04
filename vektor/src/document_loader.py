"""Document loading and text chunking utilities for Vektor RAG."""

from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def load_document(file_path: str | Path) -> List[Document]:
    """Load a TXT, MD, or PDF file into LangChain Document objects with metadata."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Allowed: {SUPPORTED_EXTENSIONS}")

    docs: List[Document] = []

    if ext in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8").strip()
        if text:
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": path.name, "page": 1},
                )
            )
    elif ext == ".pdf":
        reader = PdfReader(str(path))
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": path.name, "page": page_num},
                    )
                )

    return docs


def split_documents(
    docs: List[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> List[Document]:
    """Split documents into overlapping chunks while preserving citation metadata."""
    if not docs:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)

    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = idx

    return chunks
