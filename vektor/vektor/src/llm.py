"""LLM initialization and response parsing helpers."""

from typing import Any
from langchain_google_genai import ChatGoogleGenerativeAI
from src.config import DEFAULT_CHAT_MODEL, DEFAULT_TEMPERATURE, load_api_key


def get_chat_model(
    model_name: str = DEFAULT_CHAT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
) -> ChatGoogleGenerativeAI:
    """Create and return a configured Gemini chat model."""
    load_api_key()
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
    )


def extract_text(message: Any) -> str:
    """Safely extract plain text from a LangChain AI message."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()
