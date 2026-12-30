"""Read-only facts about this Backseat install, plus API key storage.

Everything here is read from disk or the running app, so the panel shows what is
true now. No Streamlit imports, so it can be tested on its own.
"""

from __future__ import annotations

import importlib.util
import json
import os
import stat
from collections import Counter
from datetime import datetime
from pathlib import Path

from backseat.config import Config
from backseat.mcp.folders import list_files

KEYS = {"claude": "ANTHROPIC_API_KEY", "deepseek": "DEEPSEEK_API_KEY"}
PROVIDER_NAMES = {"claude": "Claude (Anthropic)", "deepseek": "DeepSeek", "ollama": "Ollama (this PC)"}
_TEXT_SUFFIXES = {".md", ".txt", ".json", ".csv", ".html", ".htm"}  # what the indexer reads


# -- API keys -------------------------------------------------------------- #
def get_key(root: Path, name: str) -> str:
    from dotenv import dotenv_values

    return (dotenv_values(root / ".env").get(name) or os.environ.get(name) or "").strip()


def save_key(root: Path, name: str, value: str) -> None:
    """Store a key in ``.env``; an empty value removes it."""
    from dotenv import set_key

    env = root / ".env"
    env.touch(exist_ok=True)
    set_key(env, name, value.strip())
    if value.strip():
        os.environ[name] = value.strip()
    else:
        os.environ.pop(name, None)


def check_key(cfg: Config, provider: str, key: str) -> tuple[bool, str]:
    """Ask the provider for its model list: confirms the key and model, costs nothing."""
    model = getattr(cfg.llm, provider).model
    try:
        if provider == "claude":
            import anthropic
            client = anthropic.Anthropic(api_key=key, timeout=15, max_retries=0)
        else:
            from openai import OpenAI
            client = OpenAI(api_key=key, base_url=cfg.llm.deepseek.base_url, timeout=15, max_retries=0)
        models = {m.id for m in client.models.list()}
    except Exception as exc:
        code = getattr(exc, "status_code", None)
        if code in (401, 403):
            return False, "The provider rejected this key."
        return False, f"Couldn't check the key: {type(exc).__name__}" + (f" ({code})" if code else "")
    if model not in models:
        return False, f"The key works, but {model} isn't in the list of models it can use."
    return True, f"The key works and can use {model}."


# -- active model ---------------------------------------------------------- #
def active_model(cfg: Config) -> str:
    return getattr(cfg.llm, cfg.llm.provider).model


def destination(cfg: Config) -> str:
    p = cfg.llm.provider
    return "api.anthropic.com" if p == "claude" else getattr(cfg.llm, p).base_url.split("://")[-1]


def running_app(port: int = 8765) -> dict | None:
    """State of the capture app if it is running on this PC."""
    import requests

    try:
        state = requests.get(f"http://127.0.0.1:{port}/api/state", timeout=1).json()
        return state if "session_id" in state else None
    except Exception:
        return None


# -- knowledge base -------------------------------------------------------- #
def knowledge_base(cfg: Config, root: Path) -> dict:
    index = root / cfg.paths.vector_dir / "corpus" / "docs.json"
    chunks: Counter = Counter()
    vault_chunks: Counter = Counter()
    uploads: Counter = Counter()
    if index.exists():
        for d in json.loads(index.read_text(encoding="utf-8")):
            meta = d.get("metadata", {})
            if meta.get("source") == "uploads":
                uploads[Path(meta["path"]).relative_to(meta["vault"]).as_posix()] += 1
            elif "vault" in meta:
                vault_chunks[meta["vault"]] += 1
            else:
                chunks[meta.get("source", "?")] += 1
    sources = []
    for name in cfg.rag.sources:
        folder = root / cfg.paths.corpus_dir / name
        files = sum(1 for f in folder.rglob("*") if f.suffix.lower() in _TEXT_SUFFIXES) if folder.exists() else 0
        sources.append({"Source": name, "Files in folder": files, "Indexed passages": chunks[name]})

    vaults = [{"Vault": Path(v).name, "Notes": len(list_files(Path(v))) if Path(v).is_dir() else 0,
               "Indexed passages": vault_chunks[str(Path(v))], "Location": v} for v in cfg.rag.obsidian_vaults]

    total = sum(chunks.values()) + sum(vault_chunks.values()) + sum(uploads.values())
    # Mirrors Application.on_capture: lookups run only when enabled, indexed and not use_mcp.
    if not cfg.rag.enabled:
        state = "off"
    elif cfg.rag.use_mcp:
        state = "mcp_unwired"
    else:
        state = "direct" if total else "empty"
    return {
        "state": state, "passages": total, "sources": sources, "vaults": vaults, "uploads": uploads, "index": index.parent,
        "mcp_installed": importlib.util.find_spec("mcp") is not None,
    }


# -- shared folders -------------------------------------------------------- #
def folder_files(folder: Path) -> list[dict]:
    if not folder.exists():
        return []
    rows = []
    for f in sorted(folder.rglob("*")):
        if f.is_file():
            st = f.stat()
            rows.append({"File": f.relative_to(folder).as_posix(), "Size": human_size(st.st_size),
                         "Changed": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
                         "Read-only": not st.st_mode & stat.S_IWRITE})
    return rows


# -- storage --------------------------------------------------------------- #
def _usage(path: Path, pattern: str = "*") -> tuple[int, int]:
    if path.is_file():
        return 1, path.stat().st_size
    files = [f for f in path.rglob(pattern) if f.is_file()] if path.exists() else []
    return len(files), sum(f.stat().st_size for f in files)


def human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return ""


def storage(cfg: Config, root: Path, config_path: Path) -> list[dict]:
    p = cfg.paths
    rows = [
        ("Screenshots", root / p.sessions_dir, "*.png", "Every capture, unedited", "Yes"),
        ("Session records", root / p.sessions_dir, "session.json",
         "Screen text, notes, AI replies, and the list matching placeholders to real values", "Yes"),
        ("Reports", root / p.sessions_dir, "report.*", "Finished reports with real values restored", "Yes"),
        ("Uploads", root / p.library_dir, "*", "Files you uploaded, marked read-only", "Depends on the files"),
        ("Workspace", root / p.workspace_dir, "*", "Context files and copies of reports, with real values", "Yes"),
        ("Response log", root / p.data_dir / "overlay.txt", "*", "AI replies and notes as they appeared", "Yes"),
        ("App log", root / p.data_dir / cfg.logging.file, "*", "Activity and errors, including the text of notes", "Yes"),
        ("Knowledge base files", root / p.corpus_dir, "*", "Reference material you add", "Depends on the files"),
        ("Knowledge base index", root / p.vector_dir, "*", "Searchable copy of your uploads, Obsidian notes and other sources", "Depends on the files"),
        ("API keys", root / ".env", "*", "Your provider keys, in plain text", "No, but secret"),
        ("Settings", config_path, "*", "Models, hotkeys and options", "No"),
        ("Panel users", root / p.data_dir / "users.json", "*", "Usernames and hashed passwords", "No"),
    ]
    out = []
    for what, path, pattern, contents, sensitive in rows:
        files, size = _usage(path, pattern)
        location = path.relative_to(root) if path.is_relative_to(root) else path
        out.append({"What": what, "Location": str(location), "Contains": contents,
                    "Client data": sensitive, "Files": files, "Size": human_size(size)})
    return out


def model_caches() -> list[dict]:
    hf = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    rows = [("Voice, speech-to-text and search models", hf), ("OCR models", Path.home() / ".paddlex")]
    return [{"What": what, "Size": human_size(_usage(path)[1]), "Location": str(path)} for what, path in rows]


def leaves_pc(cfg: Config) -> list[dict]:
    """What each request to the AI provider contains."""
    masked = "Yes, with recognized values swapped for placeholders" if cfg.pii.enabled else "Yes, unmasked"
    return [
        {"Data": "Screenshot images", "Sent to the AI?": "No"},
        {"Data": "Voice recordings", "Sent to the AI?": "No. Transcribed on this PC and not saved"},
        {"Data": "List of real values behind placeholders", "Sent to the AI?": "No"},
        {"Data": "Text read from the screen", "Sent to the AI?": masked},
        {"Data": "Your typed and spoken notes", "Sent to the AI?": "Yes, exactly as written"},
        {"Data": "Earlier replies and the session summary", "Sent to the AI?": "Yes"},
        {"Data": "Matching knowledge base passages", "Sent to the AI?": masked + ", when lookups are working"},
    ]


def sessions(cfg: Config, root: Path) -> list[dict]:
    rows = []
    for f in sorted((root / cfg.paths.sessions_dir).glob("*/session.json"), reverse=True):
        try:
            s = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rows.append({
            "Session": f.parent.name, "Target": s.get("target") or "", "Captures": len(s.get("captures", [])),
            "Notes": len(s.get("annotations", [])), "Report": any(f.parent.glob("report.*")),
            "Size": human_size(_usage(f.parent)[1]),
        })
    return rows
