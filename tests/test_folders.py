"""Obsidian vaults, uploads and the workspace."""

import os
import stat
from pathlib import Path

import pytest
from PIL import Image

from backseat.app import Application
from backseat.config import Config
from backseat.context.vector_store import VectorStore, build_embedding_fn
from backseat.llm.base import LLMResponse
from backseat.mcp import folders
from backseat.mcp.retrieval import RAGRetriever
from backseat.ocr.stub import StubOCREngine
from backseat.pii.tokenizer import PIITokenizer
from backseat.workspace import add_upload, remove_file


def _store():
    return VectorStore(*build_embedding_fn("hash", ""))


def _write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _paths(store):
    return {Path(d.metadata["path"]).name for d in store.snapshot()[0]}


def test_split_note_keeps_headings_and_code():
    text = ("---\ntags: x\n---\n# Scan\nSee [[Tools/Nmap|the nmap note]] ![[shot.png]]\n"
            "```bash\n# not a heading\n[[ -f x ]] && echo hi\n```\n## UDP\nslow\n")
    first, second = folders.split_note("Vault > Note", text)
    assert first.startswith("Vault > Note > Scan\n") and second == "Vault > Note > Scan > UDP\nslow"
    assert "the nmap note" in first and "shot.png" not in first and "tags" not in first
    assert "# not a heading" in first and "[[ -f x ]]" in first


def test_long_text_is_split_without_loss():
    text = "\n".join(["word " * 30] * 40 + ["x" * 2000])
    parts = folders._pack(text)
    assert max(map(len, parts)) <= folders.CHUNK_CHARS
    assert "".join("".join(parts).split()) == "".join(text.split())


def test_sync_only_touches_what_changed(tmp_path):
    vault = tmp_path / "V"
    _write(vault / "a.md", "alpha")
    _write(vault / "sub" / "b.md", "beta")
    _write(vault / ".trash" / "gone.md", "hidden")
    store = _store()
    store.add("corpus:1", "other", {"source": "mitre"})
    assert folders.sync(store, [str(vault)])["added"] == 2
    assert folders.sync(store, [str(vault)]) == {"files": 0, "added": 0, "removed": 0}

    _write(vault / "a.md", "alpha changed")
    (vault / "sub" / "b.md").unlink()
    assert folders.sync(store, [str(vault)]) == {"files": 1, "added": 1, "removed": 2}
    texts = [d.text for d in store.snapshot()[0]]
    assert "other" in texts and any("alpha changed" in t for t in texts) and len(texts) == 2

    vault.rename(tmp_path / "moved")  # e.g. an unplugged drive: keep what we had
    assert folders.sync(store, [str(vault)])["removed"] == 0
    assert folders.sync(store, [])["removed"] == 1


def test_copies_of_a_note_appear_once(tmp_path):
    for name in ("one", "two", "three"):
        _write(tmp_path / "V" / f"{name}.md", "smb signing check")
    _write(tmp_path / "V" / "other.md", "smb share listing")
    store = _store()
    folders.sync(store, [str(tmp_path / "V")])
    found = RAGRetriever(store).search("smb signing check", top_k=2)
    assert found.count("smb signing check") == 1 and "smb share listing" in found


def test_index_survives_a_restart(tmp_path):
    _write(tmp_path / "V" / "a.md", "alpha")
    fn, dim = build_embedding_fn("hash", "")
    store = VectorStore(fn, dim, persist_dir=tmp_path / "idx")
    folders.sync(store, [str(tmp_path / "V")])
    store.persist()
    again = VectorStore(fn, dim, persist_dir=tmp_path / "idx")
    again.load()
    assert folders.sync(again, [str(tmp_path / "V")])["added"] == 0
    other = VectorStore(fn, dim + 1, persist_dir=tmp_path / "idx")
    other.load()  # built with a different model
    assert len(other) == 0


def test_uploads_are_read_only_and_never_replaced(tmp_path):
    lib = tmp_path / "library"
    path = add_upload(lib, "..\\..\\evil/scan.nmap", b"22/tcp open ssh")
    assert path == lib / "scan.nmap" and not path.stat().st_mode & stat.S_IWRITE
    if os.name == "nt" or os.geteuid():
        with pytest.raises(PermissionError):
            path.write_text("x")
    with pytest.raises(FileExistsError):
        add_upload(lib, "scan.nmap", b"other")
    store = _store()
    folders.sync(store, [], lib)
    assert store.snapshot()[0][0].metadata["source"] == "uploads"
    _write(tmp_path / "outside.txt", "keep")
    with pytest.raises(ValueError):
        remove_file(lib, "../outside.txt")
    remove_file(lib, "scan.nmap")
    assert folders.sync(store, [], lib)["removed"] == 1 and len(store) == 0


def test_damaged_pdf_does_not_stop_the_rest(tmp_path):
    lib = tmp_path / "library"
    add_upload(lib, "bad.pdf", b"not a pdf")
    add_upload(lib, "good.txt", b"hello")
    store = _store()
    folders.sync(store, [], lib)
    assert _paths(store) == {"good.txt"}


def test_mask_replaces_known_values_without_labels():
    tok = PIITokenizer()
    tok.tokenize("password: hunter2 on 10.0.0.5")
    masked = tok.mask("log in with hunter2, then [IP_1], 10.0.0.5 and 10.0.0.6")
    assert not tok.contains_known_pii(masked)
    assert tok.detokenize(masked) == "log in with hunter2, then 10.0.0.5, 10.0.0.5 and 10.0.0.6"


def test_notes_reach_the_ai_masked_and_context_is_written(tmp_path):
    cfg = Config()
    for name in ("data", "sessions", "corpus", "vector", "library", "workspace"):
        setattr(cfg.paths, f"{name}_dir", str(tmp_path / name))
    cfg.context.embeddings.backend = "hash"
    cfg.ocr.engine = "stub"
    cfg.tts.enabled = cfg.stt.enabled = False
    vault = tmp_path / "Lab"
    _write(vault / "ssh.md", "ssh to 10.0.0.5 then read /root/flag")
    cfg.rag.obsidian_vaults = [str(vault)]
    app = Application(cfg)
    app.ocr = StubOCREngine("ssh 10.0.0.5 as /root")
    app.screen.capture = lambda: Image.new("RGB", (40, 40))
    sent = []

    class Fake:
        name = model = "fake"

        def reason(self, system, messages, *a, **k):
            sent.append(messages[-1]["content"])
            return LLMResponse("Try [IP_1]", "fake", "fake")

    app.provider = Fake()
    app.begin(with_hotkeys=False)
    app.on_capture()
    assert len(sent) == 1 and "Lab > ssh" in sent[0] and "10.0.0.5" not in sent[0]

    _write(vault / "new.md", "ssh keys added mid-session")
    app.on_capture()
    assert "added mid-session" in sent[1]

    context = (tmp_path / "workspace" / "context" / f"{app.session.session_id}.md").read_text(encoding="utf-8")
    assert "Try 10.0.0.5" in context and "## Capture 2" in context
    app.on_report()
    out = tmp_path / "workspace" / "reports" / app.session.session_id
    assert (out / "report.md").exists() and (out / "screenshots" / "0001.png").exists()
