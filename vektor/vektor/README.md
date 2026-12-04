# VEKTOR — Multimodal Corrective RAG + MCP Research Agent

**VEKTOR** is a modular AI research and fact-checking assistant built with **Google Gemini**, **LangGraph**, **ChromaDB**, **FastMCP**, **SQLite**, **FastAPI**, and **Gradio**.

## Key Capabilities
- **Corrective RAG with Citations:** Indexes `.txt`, `.md`, and `.pdf` documents in ChromaDB (`gemini-embedding-001`), evaluates retrieval relevance, and cites `[filename, Page X]`. Automatically falls back to live web search if local documents lack evidence.
- **Model Context Protocol (MCP):** Exposes 9 standardized tools over `FastMCP` + `langchain-mcp-adapters`:
  - `rag_semantic_search`, `live_web_search`, `fetch_live_news`, `fetch_webpage_text`
  - `python_eval_math` (AST-based safe evaluator)
  - `sqlite_save_note`, `sqlite_query_notes`, `sqlite_update_note`, `sqlite_delete_note`
- **Dual Persistent Memory:** Short-term thread checkpointing (`AsyncSqliteSaver`) with session isolation + long-term SQLite notes CRUD.
- **Voice Interface:** Multimodal Speech-to-Text (Gemini) and Text-to-Speech (`gTTS`).
- **Security Hardening:** SSRF URL/IP validation (including redirect hops), AST math sandboxing, parameterized SQL queries, upload validation, and environment-based key management.

## Architecture

```text
User (Text / Voice)
   │
   ▼
Gradio UI (/) ──► FastAPI Backend (/api/*)
                        │
                        ▼
             LangGraph Agent (StateGraph)
              ├── Memory: SQLite Checkpointer (thread_id)
              └── Tools:  FastMCP Server (9 tools via stdio)
                            ├── ChromaDB (RAG)
                            ├── Live Web / News RSS / Webpage Reader
                            ├── Safe AST Math
                            └── SQLite Long-Term Notes
```
