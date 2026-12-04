"""MCP client utilities to load Vektor's FastMCP tools into LangChain."""

import sys
from pathlib import Path
from typing import List

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from mcp.client.stdio import get_default_environment

from src.config import BASE_DIR, load_api_key


def get_mcp_client() -> MultiServerMCPClient:
    """Create a MultiServerMCPClient configured for Vektor's local MCP server."""
    api_key = load_api_key()
    server_env = get_default_environment()
    server_env["GEMINI_API_KEY"] = api_key

    server_script = str(Path(BASE_DIR) / "src" / "mcp_server.py")

    return MultiServerMCPClient(
        {
            "vektor_tools": {
                "command": sys.executable,
                "args": [server_script],
                "transport": "stdio",
                "env": server_env,
            }
        }
    )


async def load_mcp_tools() -> List[BaseTool]:
    """Fetch and convert all tools from Vektor's MCP server into LangChain tools."""
    client = get_mcp_client()
    return await client.get_tools()
