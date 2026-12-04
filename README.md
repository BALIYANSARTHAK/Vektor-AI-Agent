# VEKTOR — Multimodal Voice & Text Corrective RAG + MCP Research Agent

**VEKTOR** is an end-to-end multimodal AI research and fact-checking assistant built with **Google Gemini, LangGraph, ChromaDB, FastMCP, SQLite, FastAPI, and Gradio**.

Unlike basic chatbots that rely solely on static training data or blindly trust retrieved chunks, VEKTOR evaluates document relevance (**Corrective RAG**), automatically falls back to live web research when local files lack evidence, executes standardized external tools over the **Model Context Protocol (MCP)**, maintains session-isolated and long-term **SQLite** memory, and supports both **text and voice** interaction.

---

## Key Features

- **Corrective RAG with Source Citations:** Loads `.txt`, `.md`, and `.pdf` files, splits text with overlapping chunks while preserving page metadata, indexes embeddings (`models/gemini-embedding-001`) into persistent **ChromaDB**, grades retrieval relevance before answering, and cites `[filename, Page X]`.
- **Automatic Live Research Fallback:** When local documents lack evidence, VEKTOR routes to live web search (Gemini Google Search Grounding with automatic DuckDuckGo fallback), **Google News RSS** feeds, and **SSRF-protected** webpage extraction.
- **Model Context Protocol (MCP) Tooling:** Decouples 9 modular tools inside a `FastMCP` server connected via `langchain-mcp-adapters` over `stdio`.
- **Dual Persistent Memory:**
  - *Short-term conversation memory:* LangGraph `AsyncSqliteSaver` checkpointing keyed by `thread_id` for multi-turn recall and strict session isolation.
  - *Long-term memory:* Persistent SQLite notes database with Create, Search, Update, and Delete tools.
- **Voice Interface:** Multimodal Speech-to-Text via Gemini (`types.Part.from_bytes`) and markdown-cleaned Text-to-Speech replies via `gTTS`.
- **Security Hardening:** DNS/IP-based SSRF filtering (including redirect hops), AST-sandboxed math evaluation (no `eval()`), parameterized SQL queries, upload size/extension validation, and environment-based API key loading.

---

## System Architecture

```text
  [ User: Text / Voice / Document Upload ]
                     │
                     ▼
        ┌─────────────────────────┐
        │   Gradio Web UI  (/)    │
        └────────────┬────────────┘
                     │
                     ▼
        ┌─────────────────────────┐
        │  FastAPI Backend (/api) │
        └────────────┬────────────┘
                     │
                     ▼
   ┌───────────────────────────────────────┐
   │    LangGraph Agent (StateGraph)       │
   │  • Tool routing & multi-step loops    │
   │  • Corrective RAG fallback logic      │
   │  • Tool error recovery                │
   └───────┬───────────────────────┬───────┘
           │                       │
           ▼                       ▼
┌─────────────────────┐  ┌─────────────────────────────┐
│ Persistent Memory   │  │ FastMCP Server (stdio)      │
│ (SQLite Checkpoints │  │  1. rag_semantic_search     │
│  by thread_id)      │  │  2. live_web_search         │
└─────────────────────┘  │  3. fetch_live_news         │
                         │  4. fetch_webpage_text      │
                         │  5. python_eval_math        │
                         │  6. sqlite_save_note        │
                         │  7. sqlite_query_notes      │
                         │  8. sqlite_update_note      │
                         │  9. sqlite_delete_note      │
                         └──────────────┬──────────────┘
                                        │
                                        ▼
                         ┌─────────────────────────────┐
                         │ ChromaDB + SQLite Notes DB  │
                         └─────────────────────────────┘
```

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **LLM & Multimodal STT** | Google Gemini API (`google-genai`, `langchain-google-genai`) |
| **Agent Orchestration** | LangGraph (`StateGraph`, `ToolNode`, `AsyncSqliteSaver`), LangChain |
| **RAG & Vector Store** | ChromaDB (`langchain-chroma`), Gemini Embeddings, `pypdf`, `RecursiveCharacterTextSplitter` |
| **Tool Protocol (MCP)** | `mcp` (`FastMCP`), `langchain-mcp-adapters` (`MultiServerMCPClient`) |
| **Live Web & Parsing** | Google Search Grounding, DuckDuckGo (`ddgs`), Google News RSS, `httpx`, `BeautifulSoup4` |
| **Memory & Storage** | SQLite (`sqlite3`, `aiosqlite`, `langgraph-checkpoint-sqlite`) |
| **Voice** | Gemini Multimodal Audio (STT), `gTTS` (TTS) |
| **Backend & Frontend** | FastAPI, Pydantic, Uvicorn, Gradio |
| **Testing** | `pytest` (Unit, Security, and AI Evaluation suites) |

---

## Project Structure

```text
vektor/
├── app.py                        # Unified FastAPI + Gradio entrypoint
├── Dockerfile                    # Container setup (port 7860)
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment variable template
├── .gitignore
├── README.md
├── data/
│   └── vektor_guide.txt          # Sample knowledge-base document
├── src/
│   ├── __init__.py
│   ├── config.py                 # Settings, logging, and API key loader
│   ├── llm.py                    # Gemini model initialization & response parser
│   ├── document_loader.py        # TXT/MD/PDF loader & text chunker
│   ├── vector_store.py           # Gemini embeddings & persistent ChromaDB
│   ├── rag_engine.py             # Retrieval relevance grader & cited QA
│   ├── memory_store.py           # Parameterized SQLite long-term notes CRUD
│   ├── web_tools.py              # Grounded web search (+ fallback), RSS news, SSRF-safe reader
│   ├── mcp_server.py             # FastMCP server exposing 9 tools over stdio
│   ├── mcp_client.py             # LangChain MCP client adapter
│   ├── agent.py                  # LangGraph orchestrator & SQLite checkpointing
│   ├── voice.py                  # Speech-to-Text & Text-to-Speech pipeline
│   ├── api.py                    # FastAPI REST endpoints
│   └── ui.py                     # Gradio user interface
└── tests/
    ├── conftest.py
    ├── test_unit_and_security.py # 5 unit & security tests
    └── test_evaluations.py       # 4 RAG, tool-routing, memory & voice evaluation tests
```

---

## Quickstart (Run Locally)

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/<YOUR_USERNAME>/vektor-ai-agent.git
cd vektor-ai-agent
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables
```bash
cp .env.example .env
```
Open `.env` and add your Google Gemini API key:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
```

### 3. Launch the Application
```bash
uvicorn app:app --host 0.0.0.0 --port 7860
```
- **Gradio Web UI:** `http://localhost:7860`
- **FastAPI Interactive Docs (Swagger):** `http://localhost:7860/docs`

*(Tip: Upload `data/vektor_guide.txt` or your own PDF in the sidebar to test document RAG immediately.)*

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health check |
| `POST` | `/api/upload` | Upload `.txt`, `.md`, or `.pdf` into ChromaDB |
| `POST` | `/api/chat` | Send a text message (with `session_id` and optional `speak` TTS) |
| `POST` | `/api/voice` | Upload spoken audio (`STT -> Agent -> TTS`) |
| `GET` | `/api/audio/{filename}` | Stream generated `.mp3` voice replies |

---

## Automated Testing

Run the fast offline unit and security suite (chunking, AST math sandbox, SQL injection, SSRF blocking, API validation, and secret checks):
```bash
pytest -v tests/test_unit_and_security.py
```

Run the full suite including live AI evaluations (requires `GEMINI_API_KEY` set):
```bash
pytest -v tests
```

---

## Deploy with Docker / Hugging Face Spaces

1. Create a new **Docker** Space on Hugging Face Spaces (or deploy via `Dockerfile` on Render).
2. Add `GEMINI_API_KEY` under **Settings → Secrets**.
3. The included `Dockerfile` launches `uvicorn app:app --host 0.0.0.0 --port 7860` automatically.
