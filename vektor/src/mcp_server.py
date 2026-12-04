"""FastMCP tool server exposing all 9 Vektor research, math, web, and memory tools."""

import ast
import operator
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.memory_store import delete_note, query_notes, save_note, update_note
from src.vector_store import search_documents
from src.web_tools import extract_webpage_text, get_live_news, web_search_with_grounding

mcp = FastMCP("Vektor MCP Server")

_ALLOWED_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval_ast(node: ast.AST) -> float:
    """Recursively evaluate only safe arithmetic AST nodes."""
    if isinstance(node, ast.Expression):
        return _safe_eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
        left = _safe_eval_ast(node.left)
        right = _safe_eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large.")
        return _ALLOWED_BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
        return _ALLOWED_UNARY_OPS[type(node.op)](_safe_eval_ast(node.operand))
    raise ValueError("Only basic arithmetic numbers and operators (+, -, *, /, //, %, **) are allowed.")


@mcp.tool()
def rag_semantic_search(query: str, k: int = 3) -> str:
    """Search the user's uploaded local documents by meaning and return matching excerpts with citations."""
    clean_query = query.strip()
    if not clean_query:
        return "Error: Search query cannot be empty."

    safe_k = max(1, min(int(k), 10))
    try:
        results = search_documents(clean_query, k=safe_k)
        if not results:
            return "No matching documents found in the local knowledge base."

        formatted = []
        for idx, (doc, score) in enumerate(results, start=1):
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "?")
            chunk_id = doc.metadata.get("chunk_id", "?")
            formatted.append(
                f"[{idx}] Source: {source} (Page {page}, Chunk {chunk_id}, Distance: {score:.4f})\n"
                f"{doc.page_content}"
            )
        return "\n\n".join(formatted)
    except Exception as exc:
        return f"Error searching documents: {exc}"


@mcp.tool()
def live_web_search(query: str) -> str:
    """Search the live internet for current facts, events, or information not found in local documents."""
    try:
        return web_search_with_grounding(query)
    except Exception as exc:
        return f"Error running live web search: {exc}"


@mcp.tool()
def fetch_live_news(topic: str = "top", max_items: int = 5) -> str:
    """Fetch breaking news headlines from Google News RSS for topics like top, world, business, technology, science, sports, or any search keyword."""
    try:
        articles = get_live_news(topic=topic, max_items=max_items)
        if not articles:
            return f"No recent news articles found for topic '{topic}'."
        lines = [
            f"[{i}] {a['title']}\nPublished: {a['published']}\nLink: {a['link']}"
            for i, a in enumerate(articles, start=1)
        ]
        return "\n\n".join(lines)
    except Exception as exc:
        return f"Error fetching live news: {exc}"


@mcp.tool()
def fetch_webpage_text(url: str, max_chars: int = 4000) -> str:
    """Safely fetch and extract readable text from a public http/https webpage URL."""
    try:
        return extract_webpage_text(url=url, max_chars=max_chars)
    except Exception as exc:
        return f"Error fetching webpage: {exc}"


@mcp.tool()
def python_eval_math(expression: str) -> str:
    """Safely evaluate a mathematical arithmetic expression (e.g., '(125 * 4) / 2')."""
    clean_expr = expression.strip()
    if not clean_expr:
        return "Error: Expression cannot be empty."
    if len(clean_expr) > 200:
        return "Error: Expression is too long (max 200 characters)."

    try:
        tree = ast.parse(clean_expr, mode="eval")
        result = _safe_eval_ast(tree)
        if result.is_integer():
            return f"{clean_expr} = {int(result)}"
        return f"{clean_expr} = {round(result, 6)}"
    except ZeroDivisionError:
        return "Error: Division by zero is not allowed."
    except Exception as exc:
        return f"Error evaluating expression: {exc}"


@mcp.tool()
def sqlite_save_note(content: str, category: str = "general") -> str:
    """Save a useful long-term fact, preference, or note about the user to SQLite memory. Never store passwords or API keys."""
    try:
        note = save_note(content=content, category=category)
        return f"Saved note ID {note['id']} under category '{note['category']}': {note['content']}"
    except Exception as exc:
        return f"Error saving note: {exc}"


@mcp.tool()
def sqlite_query_notes(keyword: str = "", category: str = "") -> str:
    """Retrieve saved long-term memory notes filtered by optional keyword or category. Leave both blank to list recent notes."""
    try:
        notes = query_notes(keyword=keyword, category=category)
        if not notes:
            return "No matching notes found in long-term memory."
        lines = [f"[ID {n['id']} | {n['category']}] {n['content']}" for n in notes]
        return "\n".join(lines)
    except Exception as exc:
        return f"Error querying notes: {exc}"


@mcp.tool()
def sqlite_update_note(note_id: int, new_content: str) -> str:
    """Update an existing long-term memory note using its numeric ID."""
    try:
        updated = update_note(note_id=note_id, new_content=new_content)
        if not updated:
            return f"Note ID {note_id} was not found."
        return f"Updated note ID {updated['id']}: {updated['content']}"
    except Exception as exc:
        return f"Error updating note: {exc}"


@mcp.tool()
def sqlite_delete_note(note_id: int) -> str:
    """Delete a long-term memory note using its numeric ID."""
    try:
        deleted = delete_note(note_id=note_id)
        if not deleted:
            return f"Note ID {note_id} was not found."
        return f"Deleted note ID {note_id}."
    except Exception as exc:
        return f"Error deleting note: {exc}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
