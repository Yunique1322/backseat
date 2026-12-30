"""Index Obsidian vaults and uploaded files from their folders, which are only read.

:func:`sync` compares each file's size and modified time with the index and
re-embeds only what changed, so it is cheap enough to run before a lookup.
"""

from __future__ import annotations

import html
import json
import os
import re
import sys
from pathlib import Path
from typing import Callable

import numpy as np

from backseat.context.vector_store import Document, VectorStore
from backseat.utils.logging import get_logger

log = get_logger("mcp.folders")

CHUNK_CHARS = 800
_BATCH = 256

NOTE_SUFFIXES = {".md"}
UPLOAD_SUFFIXES = {
    ".md", ".txt", ".log", ".csv", ".json", ".xml", ".html", ".htm", ".yaml", ".yml", ".conf", ".ini",
    ".sh", ".ps1", ".py", ".nmap", ".gnmap", ".pdf",
}

_FRONTMATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
_EMBED = re.compile(r"!\[\[[^\]\n]*\]\]|!\[[^\]\n]*\]\([^)\n]*\)")
# (?!\s) leaves shell tests such as [[ -f x ]] alone.
_WIKILINK = re.compile(r"\[\[(?!\s)([^\[\]|\n]+)(?:\|([^\[\]\n]+))?\]\]")
_HEADING = re.compile(r"(#{1,6})\s+(.+)")


def discover_vaults() -> list[Path]:
    """Vaults that Obsidian has opened on this computer."""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", ""))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path.home() / ".config"
    try:
        data = json.loads((base / "obsidian" / "obsidian.json").read_text(encoding="utf-8"))
        paths = [Path(v["path"]) for v in data.get("vaults", {}).values()]
    except (OSError, ValueError, KeyError):
        return []
    return sorted(p for p in paths if p.is_dir())


def list_files(folder: Path, suffixes: set[str] = NOTE_SUFFIXES) -> list[Path]:
    """Files to index, skipping hidden folders such as .obsidian and .trash."""
    return sorted(p for p in folder.rglob("*")
                  if p.suffix.lower() in suffixes
                  and not any(part.startswith(".") for part in p.relative_to(folder).parts))


def read_passages(path: Path, title: str) -> list[str]:
    """Extract a file's text as labelled passages."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return [f"{title} > page {n}\n{part}" for n, page in enumerate(_pdf_pages(path), 1) for part in _pack(page)]
    text = path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".md":
        return split_note(title, text)
    if suffix in (".html", ".htm"):
        text = re.sub(r"(?is)<(script|style)\b.*?</\1>", "", text)
        text = re.sub(r"\n\s*\n+", "\n", html.unescape(re.sub(r"<[^>]+>", " ", text)))
    return [f"{title}\n{part}" for part in _pack(text)]


def _pdf_pages(path: Path) -> list[str]:
    import pypdfium2

    pdf = pypdfium2.PdfDocument(path)
    try:
        return [page.get_textpage().get_text_range().replace("\r\n", "\n") for page in pdf]
    finally:
        pdf.close()


def split_note(title: str, text: str) -> list[str]:
    """Split a note into passages, each labelled with its title and headings."""
    text = _FRONTMATTER.sub("", text.replace("\r\n", "\n"))
    text = _EMBED.sub("", text)
    text = _WIKILINK.sub(lambda m: m.group(2) or m.group(1), text)

    passages: list[str] = []
    headings: list[tuple[int, str]] = []
    body: list[str] = []

    def flush() -> None:
        label = " > ".join([title, *(h for _, h in headings)])
        for part in _pack("\n".join(body).strip()):
            passages.append(f"{label}\n{part}")
        body.clear()

    in_code = False
    for line in text.split("\n"):
        if line.lstrip().startswith(("```", "~~~")):
            in_code = not in_code
        m = None if in_code else _HEADING.match(line)  # "# ..." in code is a comment
        if m:
            flush()
            level = len(m.group(1))
            headings[:] = [h for h in headings if h[0] < level] + [(level, m.group(2).strip())]
        else:
            body.append(line)
    flush()
    return passages


def _pack(text: str) -> list[str]:
    """Join lines into passages of up to CHUNK_CHARS."""
    out: list[str] = []
    current = ""
    for line in text.split("\n"):
        while len(line) > CHUNK_CHARS:
            out += [current.strip(), line[:CHUNK_CHARS]]
            current = ""
            line = line[CHUNK_CHARS:]
        if len(current) + len(line) + 1 > CHUNK_CHARS:
            out.append(current.strip())
            current = ""
        current += line + "\n"
    out.append(current.strip())
    return [p for p in out if p]


def sync(store: VectorStore, vaults: list[str], library: str | Path | None = None,
         progress: Callable[[float], None] | None = None) -> dict[str, int]:
    """Bring the index in line with the vaults and uploads. Leaves other documents alone."""
    roots = [(Path(v), "notes", NOTE_SUFFIXES) for v in vaults]
    if library and Path(library).is_dir():
        roots.append((Path(library), "uploads", UPLOAD_SUFFIXES))
    wanted: dict[str, tuple[Path, Path, list[int], str]] = {}
    unavailable: set[str] = set()
    for vault, source, suffixes in roots:
        if not vault.is_dir():
            log.warning("Obsidian vault not found: %s (keeping what was indexed).", vault)
            unavailable.add(str(vault))
            continue
        for f in list_files(vault, suffixes):
            try:
                st = f.stat()
            except OSError:
                continue
            wanted[str(f)] = (vault, f, [st.st_mtime_ns, st.st_size], source)

    docs, emb = store.snapshot()
    keep, known = [], set()
    for i, d in enumerate(docs):
        meta = d.metadata
        if "vault" not in meta or meta["vault"] in unavailable:
            keep.append(i)
        elif meta["path"] in wanted and wanted[meta["path"]][2] == meta["stamp"]:
            keep.append(i)
            known.add(meta["path"])

    new: list[Document] = []
    changed = 0
    for path, (vault, f, stamp, source) in wanted.items():
        if path in known:
            continue
        title = " > ".join([vault.name, *f.relative_to(vault).with_suffix("").parts])
        try:
            passages = read_passages(f, title)
        except Exception as exc:  # e.g. a locked file or a damaged PDF
            log.warning("Could not read %s: %s", f, exc)
            continue
        changed += bool(passages)
        for n, passage in enumerate(passages):
            new.append(Document(f"{source}:{path}:{n}", passage, {
                "source": source, "vault": str(vault), "path": path, "chunk": n, "stamp": stamp}))

    removed = len(docs) - len(keep)
    if new or removed:
        parts = [emb[keep]] if keep else []
        for i in range(0, len(new), _BATCH):
            parts.append(store.embed([d.text for d in new[i:i + _BATCH]]))
            if progress:
                progress(min(1.0, (i + _BATCH) / len(new)))
        store.replace([docs[i] for i in keep] + new,
                      np.vstack(parts) if parts else np.zeros((0, store.dim), dtype=np.float32))
        log.info("Folder sync: %d files updated, %d passages added, %d removed.", changed, len(new), removed)
    return {"files": changed, "added": len(new), "removed": removed}
