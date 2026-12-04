"""Core RAG pipeline with retrieval quality evaluation and source citations."""

from typing import Any, Dict, List, Tuple
from langchain_core.documents import Document

from src.llm import extract_text, get_chat_model
from src.vector_store import search_documents


def format_context(results: List[Tuple[Document, float]]) -> str:
    """Format retrieved chunks with source tags for the LLM prompt."""
    blocks = []
    for doc, score in results:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        chunk_id = doc.metadata.get("chunk_id", "?")
        blocks.append(
            f"[Source: {source} | Page {page} | Chunk {chunk_id} | Distance: {score:.4f}]\n"
            f"{doc.page_content}"
        )
    return "\n\n".join(blocks)


def evaluate_retrieval(query: str, results: List[Tuple[Document, float]]) -> Tuple[bool, str]:
    """Check whether retrieved chunks actually contain evidence to answer the query."""
    if not results:
        return False, "No documents were found in the vector store."

    context = format_context(results)
    llm = get_chat_model(temperature=0.0)

    prompt = (
        "You are a strict retrieval quality grader.\n"
        "Decide if the retrieved context below contains enough factual information "
        "to answer the user's question.\n\n"
        f"Question: {query}\n\n"
        f"Retrieved Context:\n{context}\n\n"
        "Respond in EXACTLY two lines:\n"
        "Line 1: RELEVANT or NOT_RELEVANT\n"
        "Line 2: One short sentence explaining why."
    )

    reply = extract_text(llm.invoke([("human", prompt)]))
    lines = [line.strip() for line in reply.splitlines() if line.strip()]
    verdict_line = lines[0].upper() if lines else "NOT_RELEVANT"
    reason = lines[1] if len(lines) > 1 else "No explanation provided."

    is_relevant = verdict_line.startswith("RELEVANT") and "NOT_RELEVANT" not in verdict_line
    return is_relevant, reason


def answer_with_rag(query: str, k: int = 3) -> Dict[str, Any]:
    """Retrieve context, verify relevance, and generate a cited answer."""
    results = search_documents(query, k=k)
    is_relevant, grade_reason = evaluate_retrieval(query, results)

    citations = [
        {
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page", "?"),
            "chunk_id": doc.metadata.get("chunk_id", "?"),
            "distance": round(float(score), 4),
        }
        for doc, score in results
    ]

    if not is_relevant:
        return {
            "answer": (
                "I could not find reliable evidence for this in your uploaded documents. "
                "(In Phase 4 & 6, this will trigger live web search automatically.)"
            ),
            "is_relevant": False,
            "grade_reason": grade_reason,
            "citations": citations,
        }

    context = format_context(results)
    llm = get_chat_model()

    system_msg = (
        "You are Vektor, a factual research assistant. "
        "Answer the user's question using ONLY the provided context. "
        "Cite sources inline like [filename, Page X]. "
        "If a detail is missing from the context, say so clearly."
    )
    human_msg = f"Context:\n{context}\n\nQuestion: {query}"

    answer_text = extract_text(llm.invoke([("system", system_msg), ("human", human_msg)]))

    return {
        "answer": answer_text,
        "is_relevant": True,
        "grade_reason": grade_reason,
        "citations": citations,
    }
