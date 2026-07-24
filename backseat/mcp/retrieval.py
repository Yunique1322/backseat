"""Provider-agnostic RAG retrieval.

Wraps the corpus vector store and exposes it two ways:

* :meth:`context_for` — injection mode: return a formatted knowledge block to
  splice into the context window (works with any provider, no tool calling).
* :meth:`tool_specs` + :meth:`execute` — function-calling mode: named tools
  (``mitre_lookup``, ``hacktricks_search``, ``nvd_query``, ``notes_search``,
  ``kb_search``) the LLM can call. The same tools back the native MCP server.

``nvd_query`` can optionally hit the live NVD API for a specific CVE id.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from backseat.config import Config
from backseat.context.vector_store import VectorStore, build_embedding_fn
from backseat.llm.base import ToolSpec
from backseat.utils.logging import get_logger

log = get_logger("mcp.retrieval")

_CVE_RE = re.compile(r"CVE-\d{4}-\d{4,7}", re.IGNORECASE)

# tool name -> corpus source filter (None = search all sources)
_TOOL_SOURCE = {
    "mitre_lookup": "mitre",
    "hacktricks_search": "hacktricks",
    "nvd_query": "nvd",
    "notes_search": "notes",
    "kb_search": None,
}


class RAGRetriever:
    def __init__(self, store: VectorStore, nvd_api_key: str | None = None) -> None:
        self.store = store
        self.nvd_api_key = nvd_api_key

    @classmethod
    def from_config(cls, cfg: Config) -> "RAGRetriever":
        fn, dim = build_embedding_fn(cfg.context.embeddings.backend, cfg.context.embeddings.model)
        persist_dir = Path(cfg.paths.vector_dir) / "corpus"
        store = VectorStore(fn, dim, persist_dir=persist_dir)
        store.load()
        return cls(store, nvd_api_key=cfg.nvd_api_key)

    @property
    def is_empty(self) -> bool:
        return len(self.store) == 0

    # -- search -----------------------------------------------------------
    def search(self, query: str, source: str | None = None, top_k: int = 5) -> str:
        where = {"source": source} if source else None
        results = self.store.query(query, top_k=top_k, where=where)
        return self._format(results)

    def context_for(self, query: str, top_k: int = 5) -> str:
        """Injection-mode: a single formatted knowledge block across all sources."""
        if self.is_empty or not query.strip():
            return ""
        return self.search(query, source=None, top_k=top_k)

    @staticmethod
    def _format(results: list[tuple[Any, float]]) -> str:
        if not results:
            return ""
        lines = []
        for doc, score in results:
            src = doc.metadata.get("source", "kb")
            snippet = doc.text.strip().replace("\n", " ")
            if len(snippet) > 500:
                snippet = snippet[:500] + "…"
            lines.append(f"[{src}] {snippet}")
        return "\n".join(lines)

    # -- function-calling interface --------------------------------------
    def tool_specs(self) -> list[ToolSpec]:
        def _schema(desc_hint: str) -> dict:
            return {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": desc_hint},
                    "top_k": {"type": "integer", "description": "Max results (default 5)."},
                },
                "required": ["query"],
                "additionalProperties": False,
            }

        return [
            ToolSpec("mitre_lookup",
                     "Look up MITRE ATT&CK techniques, sub-techniques, and procedures.",
                     _schema("Technique, tactic, or behavior to look up (e.g. 'NFS privilege escalation').")),
            ToolSpec("hacktricks_search",
                     "Search HackTricks for practical payloads, enumeration steps, and bypasses.",
                     _schema("Attack scenario or technique to find payloads for.")),
            ToolSpec("nvd_query",
                     "Query CVE details (CVSS, affected products, patch status). Accepts a CVE id or keywords.",
                     _schema("A CVE id (e.g. CVE-2021-41773) or product/vulnerability keywords.")),
            ToolSpec("notes_search",
                     "Search the practitioner's own notes and prior-engagement findings.",
                     _schema("What to recall from personal notes.")),
            ToolSpec("kb_search",
                     "Search the entire knowledge base across all sources.",
                     _schema("Freeform query across MITRE, HackTricks, NVD, OWASP, Exploit-DB, notes.")),
        ]

    def execute(self, name: str, args: dict) -> str:
        query = str(args.get("query", "")).strip()
        top_k = int(args.get("top_k", 5) or 5)
        if not query:
            return "No query provided."

        if name == "nvd_query":
            live = self._nvd_live(query)
            if live:
                return live

        source = _TOOL_SOURCE.get(name, None)
        result = self.search(query, source=source, top_k=top_k)
        return result or f"No results in {'the knowledge base' if source is None else source}."

    # -- optional live NVD ------------------------------------------------
    def _nvd_live(self, query: str) -> str:
        m = _CVE_RE.search(query)
        if not m:
            return ""
        cve_id = m.group(0).upper()
        try:
            import requests

            headers = {"apiKey": self.nvd_api_key} if self.nvd_api_key else {}
            resp = requests.get(
                "https://services.nvd.nist.gov/rest/json/cves/2.0",
                params={"cveId": cve_id}, headers=headers, timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()
            vulns = data.get("vulnerabilities", [])
            if not vulns:
                return ""
            cve = vulns[0]["cve"]
            desc = next((d["value"] for d in cve.get("descriptions", []) if d.get("lang") == "en"), "")
            metrics = cve.get("metrics", {})
            score = ""
            for key in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
                if key in metrics and metrics[key]:
                    cdata = metrics[key][0]["cvssData"]
                    score = f"CVSS {cdata.get('baseScore')} ({cdata.get('baseSeverity', '')})"
                    break
            return f"{cve_id}: {desc}\n{score}".strip()
        except Exception as exc:  # pragma: no cover - network dependent
            log.info("Live NVD lookup failed for %s: %s", cve_id, exc)
            return ""
