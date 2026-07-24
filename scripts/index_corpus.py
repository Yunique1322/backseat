#!/usr/bin/env python
"""Build the RAG corpus vector index.

Drop your corpus files under ``data/corpus/<source>/`` (mitre, hacktricks, nvd,
owasp, exploitdb, notes), then run:

    python scripts/index_corpus.py

Reads ``config.yaml`` (or defaults) for the embedding backend, corpus dir, and
which sources to index.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running the script directly from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backseat.config import Config
from backseat.mcp.corpus_loader import build_index
from backseat.utils.logging import setup_logging


def main() -> int:
    cfg = Config.load()
    cfg.ensure_dirs()
    setup_logging(cfg.logging.level, cfg.logging.file, cfg.paths.data_dir)
    print(f"Indexing sources {cfg.rag.sources} from {cfg.paths.corpus_dir} ...")
    store = build_index(cfg)
    print(f"Done. Indexed {len(store)} chunks -> {Path(cfg.paths.vector_dir) / 'corpus'}")
    if len(store) == 0:
        print(
            "\nNote: no documents were indexed. Add corpus files under "
            f"{cfg.paths.corpus_dir}/<source>/ and re-run."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
