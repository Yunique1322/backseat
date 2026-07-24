"""Custom MCP server exposing Backseat's RAG tools.

This is the *native* RAG path for Claude (Anthropic MCP). The same tools are also
available to any provider via function calling (see
:mod:`backseat.mcp.retrieval`), so this server is optional and only needed when
``rag.use_mcp`` is true.

Run as a standalone stdio MCP server:

    python -m backseat.mcp.server

The ``mcp`` package is imported lazily so the rest of Backseat runs without it.
"""

from __future__ import annotations

from backseat.config import Config
from backseat.mcp.retrieval import RAGRetriever
from backseat.utils.logging import get_logger, setup_logging

log = get_logger("mcp.server")


def build_server(retriever: RAGRetriever):
    """Construct an MCP ``Server`` wired to the retriever. Requires the ``mcp`` pkg."""
    try:
        from mcp.server import Server
        import mcp.types as types
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "The `mcp` package is required to run the MCP server. "
            'Install with: pip install -e ".[mcp]"'
        ) from exc

    server = Server("backseat-rag")
    specs = retriever.tool_specs()

    @server.list_tools()
    async def _list_tools():
        return [
            types.Tool(name=s.name, description=s.description, inputSchema=s.input_schema)
            for s in specs
        ]

    @server.call_tool()
    async def _call_tool(name: str, arguments: dict):
        result = retriever.execute(name, arguments or {})
        return [types.TextContent(type="text", text=result)]

    return server


async def _serve(server) -> None:  # pragma: no cover - runtime path
    from mcp.server.stdio import stdio_server

    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main() -> None:  # pragma: no cover - runtime path
    import asyncio

    cfg = Config.load()
    setup_logging(cfg.logging.level, cfg.logging.file, cfg.paths.data_dir)
    retriever = RAGRetriever.from_config(cfg)
    if retriever.is_empty:
        log.warning("RAG corpus is empty — run `python scripts/index_corpus.py` first.")
    server = build_server(retriever)
    log.info("Starting Backseat MCP RAG server (stdio)…")
    asyncio.run(_serve(server))


if __name__ == "__main__":  # pragma: no cover
    main()
