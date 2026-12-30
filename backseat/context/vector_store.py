"""Local vector store with pluggable embeddings.

Backs both session memory (recall a specific earlier interaction later) and the
RAG corpus. Two embedding backends:

* ``sentence_transformers`` — real semantic embeddings (recommended).
* ``hash`` — a dependency-free hashing embedding, deterministic and offline.
  Lower quality, but lets the store (and tests) run without torch installed.

Storage is a simple in-memory NumPy matrix with cosine similarity, optionally
persisted to a directory (``docs.json`` + ``embeddings.npy``). This keeps the
scaffold dependency-light; swap in ChromaDB later behind the same interface.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from backseat.utils.logging import get_logger

log = get_logger("context.vector_store")

EmbeddingFn = Callable[[list[str]], np.ndarray]  # list[str] -> (n, dim) float32


# --------------------------------------------------------------------------- #
# Embedding backends
# --------------------------------------------------------------------------- #
_WORD_RE = re.compile(r"[A-Za-z0-9_.]+")


def _hash_embed_factory(dim: int = 256) -> EmbeddingFn:
    """Deterministic hashing embedding — no external dependencies."""

    def embed(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in _WORD_RE.findall(text.lower()):
                h = hash(tok)
                out[i, h % dim] += 1.0
                # a second hashed slot with sign reduces collisions
                out[i, (h // dim) % dim] += -1.0 if (h & 1) else 1.0
            norm = np.linalg.norm(out[i])
            if norm > 0:
                out[i] /= norm
        return out

    return embed


def _sentence_transformers_factory(model_name: str) -> tuple[EmbeddingFn, int]:
    from sentence_transformers import SentenceTransformer  # lazy

    model = SentenceTransformer(model_name)
    dim = model.get_sentence_embedding_dimension()

    def embed(texts: list[str]) -> np.ndarray:
        vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    return embed, dim


def build_embedding_fn(backend: str, model: str) -> tuple[EmbeddingFn, int]:
    """Return ``(embed_fn, dim)`` for the requested backend.

    Falls back to the hash backend if sentence-transformers isn't installed.
    """
    backend = (backend or "hash").lower()
    if backend == "sentence_transformers":
        try:
            return _sentence_transformers_factory(model)
        except Exception as exc:  # not installed / model unavailable
            log.warning(
                "sentence-transformers unavailable (%s); falling back to hash embeddings.",
                exc,
            )
    dim = 256
    return _hash_embed_factory(dim), dim


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #
@dataclass
class Document:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorStore:
    def __init__(self, embed_fn: EmbeddingFn, dim: int, persist_dir: str | Path | None = None):
        self._embed = embed_fn
        self.dim = dim
        self.persist_dir = Path(persist_dir) if persist_dir else None
        self._docs: list[Document] = []
        self._emb: np.ndarray = np.zeros((0, dim), dtype=np.float32)
        self._lock = threading.Lock()  # keeps docs and embeddings in step

    def embed(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def snapshot(self) -> tuple[list[Document], np.ndarray]:
        with self._lock:
            return list(self._docs), self._emb

    def replace(self, docs: list[Document], emb: np.ndarray) -> None:
        """Swap the whole contents at once, so a running query never sees half."""
        with self._lock:
            self._docs, self._emb = docs, emb

    def __len__(self) -> int:
        return len(self._docs)

    # -- mutation ---------------------------------------------------------
    def add(self, doc_id: str, text: str, metadata: dict[str, Any] | None = None) -> None:
        self.add_many([doc_id], [text], [metadata or {}])

    def add_many(
        self,
        ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        if not texts:
            return
        metadatas = metadatas or [{} for _ in texts]
        vecs = self._embed(texts)
        with self._lock:
            for i, text in enumerate(texts):
                self._docs.append(Document(id=ids[i], text=text, metadata=metadatas[i]))
            self._emb = np.vstack([self._emb, vecs]) if len(self._emb) else vecs

    # -- query ------------------------------------------------------------
    def query(
        self,
        text: str,
        top_k: int = 6,
        where: dict[str, Any] | None = None,
    ) -> list[tuple[Document, float]]:
        """Return the ``top_k`` most similar documents as ``(Document, score)``."""
        docs, emb = self.snapshot()
        if not docs:
            return []
        q = self._embed([text])[0]
        sims = emb @ q  # cosine (vectors are normalized)

        idxs = np.argsort(-sims)
        results: list[tuple[Document, float]] = []
        for i in idxs:
            doc = docs[int(i)]
            if where and not _matches(doc.metadata, where):
                continue
            results.append((doc, float(sims[int(i)])))
            if len(results) >= top_k:
                break
        return results

    # -- persistence ------------------------------------------------------
    def persist(self, directory: str | Path | None = None) -> None:
        d = Path(directory or self.persist_dir or "")
        if not str(d):
            raise ValueError("No persist directory configured.")
        d.mkdir(parents=True, exist_ok=True)
        docs, emb = self.snapshot()
        # Write beside the live files, then swap, so a crash can't leave half a file.
        with (d / "docs.json.tmp").open("w", encoding="utf-8") as fh:
            json.dump(
                [{"id": x.id, "text": x.text, "metadata": x.metadata} for x in docs],
                fh, ensure_ascii=False,
            )
        np.save(d / "embeddings.tmp.npy", emb)
        (d / "docs.json.tmp").replace(d / "docs.json")
        (d / "embeddings.tmp.npy").replace(d / "embeddings.npy")
        log.info("Persisted %d docs to %s", len(docs), d)

    def load(self, directory: str | Path | None = None) -> None:
        d = Path(directory or self.persist_dir or "")
        docs_path, emb_path = d / "docs.json", d / "embeddings.npy"
        if not docs_path.exists() or not emb_path.exists():
            log.info("No persisted vector store at %s", d)
            return
        with docs_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        docs = [Document(id=x["id"], text=x["text"], metadata=x.get("metadata", {})) for x in raw]
        emb = np.load(emb_path)
        if emb.shape != (len(docs), self.dim):
            log.warning("The index at %s doesn't match the current settings; ignoring it. "
                        "Rebuild it with `python scripts/index_corpus.py`.", d)
            return
        self.replace(docs, emb)
        log.info("Loaded %d docs from %s", len(self._docs), d)


def _matches(metadata: dict[str, Any], where: dict[str, Any]) -> bool:
    return all(metadata.get(k) == v for k, v in where.items())
