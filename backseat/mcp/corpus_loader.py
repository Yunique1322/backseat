"""Index the RAG corpus into a local vector store.

Walks ``<corpus_dir>/<source>/`` for each configured source and indexes text
files (``.md``, ``.txt``, ``.json``, ``.csv``) as overlapping chunks. Sources map
to the proposal's knowledge base:

    mitre       MITRE ATT&CK (STIX JSON / markdown export)
    hacktricks  HackTricks (markdown)
    nvd         NVD / CVE feed (JSON)
    owasp       OWASP WSTG (markdown / HTML)
    exploitdb   Exploit-DB (CSV + text)
    notes       Practitioner notes (markdown / text)

This is a generic text indexer — drop the corpus files into the folders and run
``python scripts/index_corpus.py``. Format-specific parsing can be added later.
"""

from __future__ import annotations

import json
from pathlib import Path

from backseat.config import Config
from backseat.context.vector_store import VectorStore, build_embedding_fn
from backseat.mcp import folders
from backseat.utils.logging import get_logger

log = get_logger("mcp.corpus_loader")

_TEXT_SUFFIXES = {".md", ".txt", ".json", ".csv", ".html", ".htm"}


def _chunk(text: str, size: int = 800, overlap: int = 120) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def _read_file_text(path: Path) -> str:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:  # pragma: no cover
        log.warning("Could not read %s: %s", path, exc)
        return ""
    if path.suffix.lower() == ".json":
        # Pretty-print JSON so chunks are readable; fall back to raw on error.
        try:
            return json.dumps(json.loads(raw), indent=1, ensure_ascii=False)
        except Exception:
            return raw
    return raw


def load_corpus_to_store(corpus_dir: str | Path, store: VectorStore, sources: list[str]) -> int:
    """Index all files under each ``<corpus_dir>/<source>``. Returns doc count."""
    corpus_dir = Path(corpus_dir)
    total = 0
    for source in sources:
        src_dir = corpus_dir / source
        if not src_dir.exists():
            log.info("Corpus source '%s' not found at %s (skipping).", source, src_dir)
            continue
        ids, texts, metas = [], [], []
        for path in sorted(src_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in _TEXT_SUFFIXES:
                continue
            for i, chunk in enumerate(_chunk(_read_file_text(path))):
                ids.append(f"{source}:{path.name}:{i}")
                texts.append(chunk)
                metas.append({"source": source, "path": str(path), "chunk": i})
        if texts:
            store.add_many(ids, texts, metas)
            total += len(texts)
            log.info("Indexed %d chunks from source '%s'.", len(texts), source)
    return total


def build_index(cfg: Config) -> VectorStore:
    """Build and persist the corpus vector store from config."""
    fn, dim = build_embedding_fn(cfg.context.embeddings.backend, cfg.context.embeddings.model)
    persist_dir = Path(cfg.paths.vector_dir) / "corpus"
    store = VectorStore(fn, dim, persist_dir=persist_dir)
    count = load_corpus_to_store(cfg.paths.corpus_dir, store, cfg.rag.sources)
    count += folders.sync(store, cfg.rag.obsidian_vaults, Path(cfg.paths.library_dir).resolve())["added"]
    store.persist()
    log.info("Corpus index built: %d chunks -> %s", count, persist_dir)
    return store
