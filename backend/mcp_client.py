"""
mcp_client.py — MCP Client integration for discovering and invoking RAG MCP tools.
"""

import asyncio
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.fastmcp import FastMCP

from backend.config import ROOT_DIR


@dataclass
class MCPToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]


class RAGMCPClient:
    """
    Client wrapper that discovers and calls MCP tools either:
    - Over real stdio transport (launching `python -m backend.mcp_server`), OR
    - Against an in-process FastMCP server (for fast, deterministic tests).
    """

    def __init__(
        self,
        command: Optional[str] = None,
        args: Optional[list[str]] = None,
        cwd: Optional[Path] = None,
        in_process_server: Optional[FastMCP] = None,
    ):
        self.command = command or sys.executable
        self.args = args or ["-m", "backend.mcp_server"]
        self.cwd = str(cwd or ROOT_DIR)
        self.in_process_server = in_process_server

    def _server_params(self) -> StdioServerParameters:
        env = dict(os.environ)
        env["PYTHONPATH"] = self.cwd
        env.setdefault("HF_HUB_OFFLINE", "1")
        return StdioServerParameters(
            command=self.command,
            args=self.args,
            env=env,
            cwd=self.cwd,
        )

    async def alist_tools(self) -> list[MCPToolSpec]:
        if self.in_process_server is not None:
            tools = await self.in_process_server.list_tools()
            return [
                MCPToolSpec(
                    name=t.name,
                    description=t.description or "",
                    input_schema=dict(t.inputSchema or {}),
                )
                for t in tools
            ]

        async with stdio_client(self._server_params()) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.list_tools()
                return [
                    MCPToolSpec(
                        name=t.name,
                        description=t.description or "",
                        input_schema=dict(t.inputSchema or {}),
                    )
                    for t in result.tools
                ]

    async def acall_tool(self, name: str, arguments: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        args = arguments or {}
        if self.in_process_server is not None:
            raw_content = await self.in_process_server.call_tool(name, args)
            return self._parse_tool_output(raw_content)

        async with stdio_client(self._server_params()) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(name, args)
                return self._parse_tool_output(result.content)

    @staticmethod
    def _parse_tool_output(content: Any) -> dict[str, Any]:
        # FastMCP.call_tool may return (content_list, structured_dict) or list[TextContent]
        if isinstance(content, tuple) and len(content) >= 1:
            content = content[0]
        if isinstance(content, dict):
            return content
        if isinstance(content, list) and content:
            first = content[0]
            text = getattr(first, "text", None)
            if text is None and isinstance(first, dict):
                text = first.get("text")
            if isinstance(text, str):
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    return {"raw": text}
        return {"raw": str(content)}

    def list_tools(self) -> list[MCPToolSpec]:
        """Synchronous helper to discover tools from sync LangGraph/FastAPI code."""
        return _run_sync(self.alist_tools())

    def call_tool(self, name: str, arguments: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """Synchronous helper to invoke an MCP tool."""
        return _run_sync(self.acall_tool(name, arguments))


def _run_sync(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    # If invoked inside an active event loop (e.g., FastAPI async handler), run on a worker thread.
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()

