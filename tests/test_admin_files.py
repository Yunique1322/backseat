"""Control panel: uploads, workspace and Obsidian vault selection."""

import json

from test_admin import _click, _go, _sign_in, _users, root  # noqa: F401  (root is a fixture)

from backseat.config import Config
from backseat.session.models import Capture, Session


def _hash_embeddings(root):
    cfg = Config.load(root / "config.yaml")
    cfg.context.embeddings.backend = "hash"
    cfg.save(root / "config.yaml")


def test_upload_is_indexed_then_deleted(root):
    _hash_embeddings(root)
    at = _go(_sign_in(), "Files")
    at.file_uploader(key="uploads").set_value(("scan.nmap", b"22/tcp open ssh", "text/plain"))
    _click(at, "Upload")
    assert (root / "data/library/scan.nmap").read_bytes() == b"22/tcp open ssh"
    docs = json.loads((root / "data/vector/corpus/docs.json").read_text())
    assert [d["metadata"]["source"] for d in docs] == ["uploads"]

    at.button(key="upload_delete").click().run()
    assert not at.exception
    assert not (root / "data/library/scan.nmap").exists()
    assert json.loads((root / "data/vector/corpus/docs.json").read_text()) == []


def test_vault_is_chosen_and_synced(root, tmp_path_factory):
    _hash_embeddings(root)
    vault = tmp_path_factory.mktemp("Lab")
    (vault / "ssh.md").write_text("# Login\nuse a key")
    at = _go(_sign_in(), "Knowledge base")
    at.multiselect(key="vaults").set_value([str(vault)])
    _click(at, "Save and sync")
    assert Config.load(root / "config.yaml").rag.obsidian_vaults == [str(vault)]
    assert any("1 notes updated" in s.value for s in at.success)
    assert (vault / "ssh.md").read_text() == "# Login\nuse a key"


def test_report_from_a_saved_session_and_viewer_limits(root):
    folder = root / "data/sessions/s1"
    folder.mkdir(parents=True)
    session = Session(session_id="s1", started_at="2026-01-01", target="Lab")
    session.captures.append(Capture(index=1, timestamp="t", screenshot_path=""))
    (folder / "session.json").write_text(json.dumps(session.to_dict()))
    at = _go(_sign_in(), "Files")
    at.button(key="create_report").click().run()
    assert not at.exception and (root / "data/workspace/reports/s1/report.md").exists()

    _users(root).create("sam", "longenough1")
    viewer = _go(_sign_in("sam", "longenough1"), "Files")
    assert [b.label for b in viewer.main.button] == []
