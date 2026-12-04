"""LangGraph agent orchestrator with MCP tools and SQLite persistent memory."""

from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.config import DATA_DIR
from src.llm import extract_text, get_chat_model
from src.mcp_client import load_mcp_tools

CHECKPOINT_DB_PATH = DATA_DIR / "vektor_checkpoints.db"

VEKTOR_SYSTEM_PROMPT = """You are VEKTOR, a reliable AI research and fact-checking assistant.

Follow these rules strictly:
1. Do NOT call tools for simple greetings or general conversation (e.g., "Hi", "Who are you?").
2. Local-first RAG: Use `rag_semantic_search` first when asked about uploaded documents, handbooks, or personal files. Cite sources like [filename, Page X].
3. Corrective RAG fallback: After receiving results from `rag_semantic_search`, evaluate whether they actually answer the question. If local documents lack the answer or are unrelated, automatically fall back to `live_web_search` (unless the user explicitly asked ONLY about local files) and cite web sources/URLs.
4. Live news & URLs: Use `fetch_live_news` for breaking/current headlines, and `fetch_webpage_text` when asked to read or summarize a specific URL.
5. Math: Use `python_eval_math` for arithmetic calculations instead of doing math in your head.
6. Long-term memory: Use `sqlite_save_note`, `sqlite_query_notes`, `sqlite_update_note`, and `sqlite_delete_note` to store or recall durable user facts and preferences across sessions. NEVER store passwords, API keys, or sensitive personal secrets.
7. Never invent facts or tool outputs. Clearly distinguish between local document citations and live web sources."""


def build_agent(tools: List[BaseTool], checkpointer: Any = None):
    """Build and compile the LangGraph StateGraph workflow."""
    llm = get_chat_model()
    llm_with_tools = llm.bind_tools(tools)

    async def agent_node(state: MessagesState) -> Dict[str, Any]:
        messages = [SystemMessage(content=VEKTOR_SYSTEM_PROMPT)] + state["messages"]
        response = await llm_with_tools.ainvoke(messages)
        return {"messages": [response]}

    workflow = StateGraph(MessagesState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(tools, handle_tool_errors=True))

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", tools_condition)
    workflow.add_edge("tools", "agent")

    return workflow.compile(checkpointer=checkpointer)


async def run_agent(
    query: str,
    tools: Optional[List[BaseTool]] = None,
    checkpointer: Any = None,
    thread_id: str = "default",
) -> Dict[str, Any]:
    """Run one user query through the Vektor LangGraph agent and return answer + tool trace."""
    active_tools = tools if tools is not None else await load_mcp_tools()
    app = build_agent(active_tools, checkpointer=checkpointer)

    config: Dict[str, Any] = {"recursion_limit": 12}
    if checkpointer is not None:
        config["configurable"] = {"thread_id": thread_id}

    result = await app.ainvoke(
        {"messages": [HumanMessage(content=query)]},
        config=config,
    )

    all_messages = result["messages"]
    last_human_idx = max(
        i for i, m in enumerate(all_messages) if isinstance(m, HumanMessage)
    )
    tools_used: List[str] = []
    for msg in all_messages[last_human_idx:]:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                tools_used.append(tc["name"])

    final_answer = extract_text(all_messages[-1])
    return {
        "answer": final_answer,
        "tools_used": tools_used,
    }


async def run_agent_with_memory(
    query: str,
    thread_id: str = "default",
    tools: Optional[List[BaseTool]] = None,
    db_path: Path = CHECKPOINT_DB_PATH,
) -> Dict[str, Any]:
    """Run one user query with persistent SQLite conversation checkpointing."""
    active_tools = tools if tools is not None else await load_mcp_tools()
    async with AsyncSqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        await checkpointer.setup()
        return await run_agent(
            query=query,
            tools=active_tools,
            checkpointer=checkpointer,
            thread_id=thread_id,
        )
