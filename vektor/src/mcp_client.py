"""MCP client utilities to load Vektor's FastMCP tools into LangChain."""

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import mcp.client.stdio as mcp_stdio

_ORIG_STDIO_CLIENT = getattr(mcp_stdio, "_vektor_orig_stdio_client", mcp_stdio.stdio_client)
mcp_stdio._vektor_orig_stdio_client = _ORIG_STDIO_CLIENT


def _get_safe_errlog(errlog):
    """Ensure errlog has a valid OS file descriptor (fixes Colab/Gradio 'fileno' error)."""
    try:
        if errlog is not None:
            errlog.fileno()
            return errlog
    except Exception:
        pass

    if sys.__stderr__ is not None:
        try:
            sys.__stderr__.fileno()
            return sys.__stderr__
        except Exception:
            pass

    return open(os.devnull, "w", encoding="utf-8")


@asynccontextmanager
async def _safe_stdio_client(server, errlog=sys.stderr):
    safe_errlog = _get_safe_errlog(errlog)
    close_after = safe_errlog not in (errlog, sys.__stderr__)
    try:
        async with _ORIG_STDIO_CLIENT(server, errlog=safe_errlog) as streams:
            yield streams
    finally:
        if close_after:
            safe_errlog.close()


# Patch mcp.client.stdio and any already-imported modules referencing stdio_client
for _mod in list(sys.modules.values()):
    if _mod is not None and getattr(_mod, "stdio_client", None) is _ORIG_STDIO_CLIENT:
        setattr(_mod, "stdio_client", _safe_stdio_client)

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
