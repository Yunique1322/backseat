"""Dual-source report generation.

The report is reconstructed from two sources at once:

* **Source 1 — LLM narrative**: the coherent engagement story. If a provider is
  reachable, it drafts the executive summary + key findings from the ordered
  per-capture analysis; otherwise the stored rolling summary is used.
* **Source 2 — screenshot evidence**: every capture, embedded with its timestamp,
  spoken annotations, and per-capture analysis.

A final local step detokenizes the draft — real IPs/hosts/creds are substituted
back from the session token map. None of those values ever touched a network.
"""

from __future__ import annotations

import html as _html
import re
from datetime import datetime, timezone
from pathlib import Path

from backseat.config import Config
from backseat.report.detokenize import detokenize
from backseat.utils.logging import get_logger

if False:  # typing only
    from backseat.session.models import Session

log = get_logger("report.generator")

_TEMPLATE_PATH = Path(__file__).parent / "templates" / "report.md.tmpl"


class ReportGenerator:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    # -- public -----------------------------------------------------------
    def generate(self, session: "Session", out_dir: str | Path) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tmap = session.token_map

        summary_md = detokenize(self._summary(session), tmap)
        timeline_md = self._timeline(session, tmap, out_dir)

        provider_name, model = self._provider_ident(session)
        body = self._template().format(
            target=session.target or "(unspecified target)",
            session_id=session.session_id,
            started_at=session.started_at,
            generated_at=datetime.now(timezone.utc).isoformat(),
            capture_count=len(session.captures),
            provider=provider_name,
            model=model,
            summary=summary_md or "_No summary available._",
            timeline=timeline_md or "_No captures recorded._",
        )

        md_path = out_dir / "report.md"
        md_path.write_text(body, encoding="utf-8")
        log.info("Wrote %s", md_path)

        if self.cfg.report.format == "html":
            html_path = out_dir / "report.html"
            html_path.write_text(_md_to_html(body, session.target), encoding="utf-8")
            log.info("Wrote %s", html_path)
            return html_path
        return md_path

    # -- sources ----------------------------------------------------------
    def _summary(self, session: "Session") -> str:
        """LLM-drafted findings body (tokenized), falling back to rolling summary."""
        narrative = self._narrative(session)
        if not narrative.strip():
            return session.rolling_summary
        try:
            from backseat.llm.factory import build_llm_provider
            from backseat.llm.prompts import REPORT_SYSTEM, report_user_prompt

            provider = build_llm_provider(self.cfg)
            drafted = provider.complete(REPORT_SYSTEM, report_user_prompt(narrative)).text
            if drafted.strip():
                return drafted
        except Exception as exc:
            log.warning("LLM report draft failed (%s); using stored summary.", exc)
        return session.rolling_summary or narrative

    @staticmethod
    def _narrative(session: "Session") -> str:
        lines: list[str] = []
        for cap in session.captures:
            resp = session.response_for(cap.index)
            if resp and resp.text.strip():
                lines.append(f"[capture {cap.index}] {resp.text.strip()}")
            for ann in session.annotations_for(cap.index):
                lines.append(f"  (operator note) {ann.transcript}")
        return "\n".join(lines)

    def _timeline(self, session: "Session", tmap: dict, out_dir: Path) -> str:
        blocks: list[str] = []
        for cap in session.captures:
            parts = [f"### Capture {cap.index} — {cap.timestamp}"]
            meta = f"_OCR engine: {cap.ocr_engine or 'n/a'}"
            if cap.dark_inverted:
                meta += ", dark-inverted"
            meta += "_"
            parts.append(meta)

            if cap.screenshot_path:
                rel = self._relpath(cap.screenshot_path, out_dir)
                parts.append(f"![capture {cap.index}]({rel})")

            notes = session.annotations_for(cap.index)
            if notes:
                joined = "; ".join(detokenize(a.transcript, tmap) for a in notes)
                parts.append(f"**Operator notes:** {joined}")

            resp = session.response_for(cap.index)
            if resp and resp.text.strip():
                parts.append("**Analysis:**\n\n" + detokenize(resp.text.strip(), tmap))

            blocks.append("\n\n".join(parts))
        return "\n\n---\n\n".join(blocks)

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _relpath(screenshot_path: str, out_dir: Path) -> str:
        try:
            return Path(screenshot_path).relative_to(out_dir).as_posix()
        except ValueError:
            # Fall back to screenshots/<name> (screenshots live under the session dir)
            return f"screenshots/{Path(screenshot_path).name}"

    @staticmethod
    def _provider_ident(session: "Session") -> tuple[str, str]:
        for r in session.responses:
            if r.provider:
                return r.provider, r.model
        return "n/a", "n/a"

    def _template(self) -> str:
        try:
            return _TEMPLATE_PATH.read_text(encoding="utf-8")
        except Exception:  # pragma: no cover
            return (
                "# Engagement Report — {target}\n\n"
                "- Session: {session_id}\n- Started: {started_at}\n"
                "- Generated: {generated_at}\n- Captures: {capture_count}\n"
                "- LLM: {provider} ({model})\n\n## Executive Summary\n\n{summary}\n\n"
                "## Findings & Timeline\n\n{timeline}\n"
            )


# --------------------------------------------------------------------------- #
# Minimal Markdown -> HTML (headings, images, bold, paragraphs). Enough for a
# self-contained report; the Markdown file remains canonical.
# --------------------------------------------------------------------------- #
def _md_to_html(md: str, title: str | None) -> str:
    out_lines: list[str] = []
    for block in md.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        if block == "---":
            out_lines.append("<hr>")
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", block)
        if m:
            level = len(m.group(1))
            out_lines.append(f"<h{level}>{_html.escape(m.group(2))}</h{level}>")
            continue
        img = re.match(r"^!\[(.*?)\]\((.*?)\)$", block)
        if img:
            out_lines.append(f'<img alt="{_html.escape(img.group(1))}" '
                             f'src="{_html.escape(img.group(2))}" style="max-width:100%">')
            continue
        text = _html.escape(block)
        text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
        text = text.replace("\n", "<br>")
        out_lines.append(f"<p>{text}</p>")
    body = "\n".join(out_lines)
    safe_title = _html.escape(title or "Engagement Report")
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{safe_title}</title>"
        "<style>body{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:900px;"
        "margin:2rem auto;padding:0 1rem;line-height:1.5}img{border:1px solid #ccc}"
        "hr{border:0;border-top:1px solid #ddd;margin:2rem 0}</style></head><body>"
        f"{body}</body></html>"
    )
