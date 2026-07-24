"""Session memory — semantic recall of prior interactions within an engagement.

Every capture, annotation, and LLM response is embedded into a per-session
:class:`VectorStore` at capture time. When a new capture arrives, the most
semantically relevant prior interactions are retrieved and injected alongside the
verbatim recent history — so a finding from capture 3 can resurface at capture 47
without carrying all 47 interactions in full.
"""

from __future__ import annotations

from typing import Iterable

from backseat.context.vector_store import Document, VectorStore
from backseat.utils.logging import get_logger

if False:  # typing only
    from backseat.session.models import Annotation, Capture

log = get_logger("context.session_memory")


class SessionMemory:
    def __init__(self, store: VectorStore) -> None:
        self.store = store

    # -- ingest -----------------------------------------------------------
    def add_capture(self, capture: "Capture") -> None:
        if capture.tokenized_text.strip():
            self.store.add(
                f"cap-{capture.index}",
                capture.tokenized_text,
                {"kind": "capture", "index": capture.index},
            )

    def add_response(self, capture_index: int, text: str) -> None:
        if text.strip():
            self.store.add(
                f"resp-{capture_index}",
                text,
                {"kind": "response", "index": capture_index},
            )

    def add_annotation(self, annotation: "Annotation") -> None:
        if annotation.transcript.strip():
            self.store.add(
                f"ann-{annotation.id}",
                annotation.transcript,
                {"kind": "annotation", "index": annotation.capture_index},
            )

    # -- recall -----------------------------------------------------------
    def retrieve(
        self,
        query_text: str,
        top_k: int = 6,
        exclude_indices: Iterable[int] | None = None,
    ) -> list[tuple[Document, float]]:
        """Return relevant prior interactions, skipping captures already shown verbatim."""
        if not query_text.strip() or len(self.store) == 0:
            return []
        exclude = set(exclude_indices or [])
        # Over-fetch, then filter out excluded capture indices.
        raw = self.store.query(query_text, top_k=top_k + len(exclude) + 4)
        out: list[tuple[Document, float]] = []
        for doc, score in raw:
            if doc.metadata.get("index") in exclude:
                continue
            out.append((doc, score))
            if len(out) >= top_k:
                break
        return out
