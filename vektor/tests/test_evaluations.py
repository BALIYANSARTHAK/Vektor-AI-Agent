"""End-to-end AI evaluation and integration tests for RAG, tools, memory, and voice."""

import asyncio
from pathlib import Path

from src.agent import run_agent_with_memory
from src.mcp_client import load_mcp_tools
from src.rag_engine import answer_with_rag
from src.voice import text_to_speech


def test_rag_evaluation_relevant_vs_irrelevant():
    pos = answer_with_rag("What is Vektor's Corrective RAG Policy?", k=3)
    assert pos["is_relevant"] is True
    assert any(c["source"] == "vektor_guide.txt" for c in pos["citations"])
    assert "vektor_guide.txt" in pos["answer"]

    neg = answer_with_rag("What is the chemical boiling point of liquid helium?", k=3)
    assert neg["is_relevant"] is False


def test_tool_selection_evaluation(tmp_path: Path):
    tools_db = tmp_path / "eval_tools.db"

    async def _run():
        tools = await load_mcp_tools()

        greet = await run_agent_with_memory(
            "Hi there!", thread_id="eval_greet", tools=tools, db_path=tools_db
        )
        assert greet["tools_used"] == []

        math_res = await run_agent_with_memory(
            "Calculate (45 * 2) + 10 using math.",
            thread_id="eval_math",
            tools=tools,
            db_path=tools_db,
        )
        assert "python_eval_math" in math_res["tools_used"]
        assert "100" in math_res["answer"]

        rag_res = await run_agent_with_memory(
            "According to vektor_guide.txt, what is the citation standard?",
            thread_id="eval_rag",
            tools=tools,
            db_path=tools_db,
        )
        assert "rag_semantic_search" in rag_res["tools_used"]

    asyncio.run(_run())


def test_memory_and_session_isolation(tmp_path: Path):
    ckpt_db = tmp_path / "eval_checkpoints.db"

    async def _run():
        tools = await load_mcp_tools()

        await run_agent_with_memory(
            "For this chat only, my project codename is Orion-7.",
            thread_id="session_alpha",
            tools=tools,
            db_path=ckpt_db,
        )
        recalled = await run_agent_with_memory(
            "What is my project codename?",
            thread_id="session_alpha",
            tools=tools,
            db_path=ckpt_db,
        )
        assert "orion-7" in recalled["answer"].lower()

        isolated = await run_agent_with_memory(
            "What is my project codename from this chat?",
            thread_id="session_beta",
            tools=tools,
            db_path=ckpt_db,
        )
        assert "orion-7" not in isolated["answer"].lower()

    asyncio.run(_run())


def test_voice_tts_output(tmp_path: Path):
    audio_file = text_to_speech("Vektor evaluation check passed.", output_path=tmp_path / "eval.mp3")
    assert audio_file.exists()
    assert audio_file.stat().st_size > 1000
