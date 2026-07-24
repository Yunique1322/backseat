"""Context window assembly.

Builds the ``(system, messages)`` pair for one HK-1 capture, implementing the
hybrid model:

    SYSTEM  = red-team system prompt + rolling summary (orientation)
    MESSAGES:
      [relevant earlier context retrieved from the vector DB]  (folded into the
       first/new user turn as a labeled block)
      last-N interaction pairs, verbatim (user = capture[+notes], assistant = analysis)
      NEW CAPTURE  (final user turn) + any RAG knowledge

A rough char-based budget trims the oldest verbatim pairs if the window would
exceed ``max_context_tokens``.
"""

from __future__ import annotations

from backseat.config import ContextCfg
from backseat.context.session_memory import SessionMemory
from backseat.llm.base import Message
from backseat.llm.prompts import RED_TEAM_SYSTEM

if False:  # typing only
    from backseat.session.models import Capture, Session

_CHARS_PER_TOKEN = 4  # rough heuristic for budgeting


class ContextWindowBuilder:
    def __init__(self, cfg: ContextCfg) -> None:
        self.cfg = cfg

    def build(
        self,
        session: "Session",
        memory: SessionMemory,
        new_capture: "Capture",
        rag_context: str | None = None,
    ) -> tuple[str, list[Message]]:
        # --- system: prompt + rolling summary ---
        summary = session.rolling_summary.strip() or "(engagement just started)"
        system = (
            f"{RED_TEAM_SYSTEM}\n\n"
            f"=== ENGAGEMENT SUMMARY (orientation) ===\n{summary}"
        )

        # --- verbatim last-N history (excluding the new capture) ---
        history = [c for c in session.captures if c.index != new_capture.index]
        history = history[-self.cfg.last_n_verbatim:]
        history_indices = {c.index for c in history}

        messages: list[Message] = []
        for cap in history:
            messages.append({"role": "user", "content": self._capture_user_text(session, cap)})
            resp = session.response_for(cap.index)
            messages.append(
                {"role": "assistant", "content": resp.text if resp else "(no analysis recorded)"}
            )

        # --- retrieval: relevant earlier interactions not already shown ---
        retrieved = memory.retrieve(
            new_capture.tokenized_text,
            top_k=self.cfg.retrieval_top_k,
            exclude_indices=history_indices | {new_capture.index},
        )

        # --- final new-capture user turn ---
        parts: list[str] = []
        if retrieved:
            lines = [
                f"- [capture {d.metadata.get('index', '?')} · {d.metadata.get('kind', '')}] {d.text}"
                for d, _ in retrieved
            ]
            parts.append("RELEVANT EARLIER CONTEXT (retrieved):\n" + "\n".join(lines))
        if rag_context:
            parts.append("RELEVANT KNOWLEDGE (RAG):\n" + rag_context)
        parts.append("NEW CAPTURE:\n" + self._capture_user_text(session, new_capture))
        messages.append({"role": "user", "content": "\n\n".join(parts)})

        messages = self._enforce_budget(messages)
        return system, messages

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _capture_user_text(session: "Session", cap: "Capture") -> str:
        text = cap.tokenized_text.strip() or "(no OCR text extracted)"
        notes = session.annotations_for(cap.index)
        if notes:
            joined = "; ".join(a.transcript for a in notes)
            text += f"\n[Operator notes: {joined}]"
        return text

    def _enforce_budget(self, messages: list[Message]) -> list[Message]:
        """Drop oldest verbatim pairs (keeping the final new-capture turn) if over budget."""
        budget_chars = self.cfg.max_context_tokens * _CHARS_PER_TOKEN

        def total() -> int:
            return sum(len(m["content"]) for m in messages)

        # Never drop the last message (the new capture). Drop from the front in pairs.
        while total() > budget_chars and len(messages) > 1:
            # remove oldest user+assistant pair
            del messages[0]
            if len(messages) > 1:
                del messages[0]
        return messages
