"""The two folders shared with the person using Backseat.

* ``library``   - files they upload. Marked read-only; Backseat only searches them.
* ``workspace`` - files Backseat writes: a running context file and finished reports.

Workspace files contain real values, like the reports, and are never sent anywhere.
"""

from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path
from typing import TYPE_CHECKING

from backseat.report.detokenize import detokenize
from backseat.utils.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from backseat.session.models import Session

log = get_logger("workspace")


# -- uploads (read-only) ---------------------------------------------------- #
def add_upload(library: Path, name: str, data: bytes) -> Path:
    """Save an uploaded file and mark it read-only. Never replaces a file."""
    name = Path(name.replace("\\", "/")).name.strip()
    if not name or name.startswith("."):
        raise ValueError("That file name can't be used.")
    library.mkdir(parents=True, exist_ok=True)
    path = library / name
    with path.open("xb") as fh:  # fails if it exists
        fh.write(data)
    path.chmod(stat.S_IREAD)
    return path


def remove_file(folder: Path, relative: str) -> None:
    """Delete one file, refusing anything outside ``folder``."""
    path = (folder / relative).resolve()
    if not path.is_relative_to(folder.resolve()) or not path.is_file():
        raise ValueError("That file isn't in this folder.")
    path.chmod(stat.S_IWRITE | stat.S_IREAD)  # Windows won't delete read-only files
    path.unlink()


# -- workspace (written by Backseat) ----------------------------------------- #
def write_context(workspace: str | Path, session: "Session") -> Path | None:
    """Rewrite the session's context file: summary, then each capture with its notes."""
    if not session.captures:
        return None

    def real(text: str) -> str:
        return detokenize(text or "", session.token_map).strip()

    lines = [f"# {session.target or 'Session'} ({session.session_id})", "", "## Summary", "",
             real(session.rolling_summary) or "No summary yet. One is written every few captures.", ""]
    for cap in session.captures:
        lines += [f"## Capture {cap.index}", "", cap.timestamp, ""]
        resp = session.response_for(cap.index)
        lines += [real(resp.text) if resp else "No reply was recorded.", ""]
        lines += [f"- Note: {real(a.transcript)}" for a in session.annotations_for(cap.index)] + [""]

    path = Path(workspace) / "context" / f"{session.session_id}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, path)
    return path


def publish_report(workspace: str | Path, session: "Session", report: Path) -> Path:
    """Copy a report and its screenshots to ``reports/<session>/``."""
    out = Path(workspace) / "reports" / session.session_id
    out.mkdir(parents=True, exist_ok=True)
    shots = report.parent / "screenshots"
    if shots.is_dir():
        shutil.copytree(shots, out / "screenshots", dirs_exist_ok=True)
    return Path(shutil.copy2(report, out / report.name))
