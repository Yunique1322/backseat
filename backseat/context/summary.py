"""Rolling engagement summary.

A compact (~200-token) orientation that sits at the top of every system prompt:
target, phase, key findings, current objective. This is NOT the memory store
(that's the vector DB) — it's a navigation aid so the LLM always knows where it
is in the engagement even when retrieved context is fragmented.

Refreshed every N captures by asking the provider to fold recent interactions
into the previous summary.
"""

from __future__ import annotations

from backseat.llm.base import LLMProvider
from backseat.llm.prompts import SUMMARY_SYSTEM, summary_user_prompt
from backseat.utils.logging import get_logger

if False:  # typing only
    from backseat.session.models import Session

log = get_logger("context.summary")


class RollingSummary:
    def __init__(self, refresh_every: int = 5) -> None:
        self.refresh_every = max(1, refresh_every)

    def should_refresh(self, capture_count: int) -> bool:
        return capture_count > 0 and capture_count % self.refresh_every == 0

    def maybe_refresh(self, provider: LLMProvider, session: "Session") -> bool:
        """Refresh the session's rolling summary if due. Returns True if refreshed."""
        if not self.should_refresh(len(session.captures)):
            return False
        try:
            recent = self._recent_text(session, self.refresh_every)
            new_summary = provider.complete(
                SUMMARY_SYSTEM,
                summary_user_prompt(session.rolling_summary, recent),
            ).text
            if new_summary:
                session.rolling_summary = new_summary
                log.info("Rolling summary refreshed (%d captures).", len(session.captures))
                return True
        except Exception as exc:  # never let summary refresh break the capture flow
            log.warning("Rolling summary refresh failed: %s", exc)
        return False

    @staticmethod
    def _recent_text(session: "Session", n: int) -> str:
        lines: list[str] = []
        for cap in session.captures[-n:]:
            lines.append(f"[capture {cap.index}] {cap.tokenized_text}")
            for ann in session.annotations_for(cap.index):
                lines.append(f"  (operator note) {ann.transcript}")
            resp = session.response_for(cap.index)
            if resp:
                lines.append(f"  (analysis) {resp.text}")
        return "\n".join(lines)
