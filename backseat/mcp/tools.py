"""Canonical RAG tool definitions, shared by the function-calling path and the
native MCP server.

The authoritative tool list (names, descriptions, schemas) lives on
:class:`~backseat.mcp.retrieval.RAGRetriever` via ``tool_specs()``; this module
adds the small glue needed to register those same tools on an MCP server.
"""

from __future__ import annotations

from backseat.mcp.retrieval import RAGRetriever


def tool_specs(retriever: RAGRetriever):
    """Return the shared ToolSpec list (see RAGRetriever.tool_specs)."""
    return retriever.tool_specs()


def call_tool(retriever: RAGRetriever, name: str, arguments: dict) -> str:
    """Dispatch an MCP/function tool call to the retriever."""
    return retriever.execute(name, arguments or {})
