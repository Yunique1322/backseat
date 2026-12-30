"""Control panel: accounts, permissions, keys, settings and knowledge base status."""

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from backseat.admin import status
from backseat.admin.users import UserError, UserStore
from backseat.config import Config

PANEL = Path(__file__).resolve().parent.parent / "backseat" / "admin" / "panel.py"


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("BACKSEAT_CONFIG", str(tmp_path / "config.yaml"))
    for name in status.KEYS.values():
        monkeypatch.setenv(name, "")
    monkeypatch.setattr(status, "running_app", lambda port=8765: None)
    monkeypatch.setattr(status, "model_caches", lambda: [])
    Config().save(tmp_path / "config.yaml")
    return tmp_path


def _sign_in(name="admin", password="password"):
    at = AppTest.from_file(str(PANEL), default_timeout=20).run()
    at.text_input(key="login_name").set_value(name)
    at.text_input(key="login_password").set_value(password)
    at.button[0].click().run()
    assert not at.exception
    return at


def _go(at, page):
    at.radio(key="page").set_value(page).run()
    assert not at.exception, at.exception
    return at


def _click(at, label):
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception, at.exception
    return at


def _users(root):
    return UserStore(root / "data" / "users.json")


def test_wrong_password_shows_nothing(root):
    at = _sign_in(password="nope")
    assert at.error and "user" not in at.session_state
    assert not at.sidebar.radio


def test_every_page_renders_for_admin(root):
    at = _sign_in()
    assert any("default password" in w.value for w in at.warning)
    for page in at.radio(key="page").options:
        _go(at, page)


def test_admin_creates_a_viewer_who_cannot_reach_keys_or_change_settings(root):
    at = _go(_sign_in(), "Users")
    at.text_input(key="new_name").set_value("Sam")
    at.text_input(key="new_password").set_value("longenough1")
    at.text_input(key="new_password_again").set_value("longenough1")
    _click(at, "Create user")
    assert _users(root).get("sam")["role"] == "viewer"
    assert "longenough1" not in (root / "data" / "users.json").read_text()

    viewer = _sign_in("sam", "longenough1")
    assert not {"API keys", "Users"} & set(viewer.radio(key="page").options)
    _go(viewer, "Settings")
    assert viewer.selectbox(key="set_provider").disabled

    _users(root).delete("sam")
    viewer.run()
    assert "user" not in viewer.session_state


def test_mismatched_passwords_create_no_user(root):
    at = _go(_sign_in(), "Users")
    at.text_input(key="new_name").set_value("sam")
    at.text_input(key="new_password").set_value("longenough1")
    at.text_input(key="new_password_again").set_value("different11")
    _click(at, "Create user")
    assert at.error and _users(root).get("sam") is None


def test_saving_and_removing_a_key(root):
    at = _go(_sign_in(), "API keys")
    at.text_input(key="new_claude").set_value("sk-ant-secret-1234")
    at.button(key="FormSubmitter:key_claude-Save key").click().run()
    assert status.get_key(root, "ANTHROPIC_API_KEY") == "sk-ant-secret-1234"
    shown = " ".join(m.value for m in at.markdown)
    assert "1234" in shown and "sk-ant-secret" not in shown
    at.button(key="remove_claude").click().run()
    assert status.get_key(root, "ANTHROPIC_API_KEY") == ""


def test_settings_are_saved_to_config(root):
    at = _go(_sign_in(), "Settings")
    at.selectbox(key="set_provider").set_value("claude")
    at.selectbox(key="set_stt_device").set_value("cpu")
    _click(at, "Save settings")
    cfg = Config.load(root / "config.yaml")
    assert (cfg.llm.provider, cfg.stt.device) == ("claude", "cpu")


def test_password_change_clears_the_default_warning(root):
    at = _go(_sign_in(), "My account")
    at.text_input(key="old_password").set_value("password")
    at.text_input(key="my_password").set_value("much-better-1")
    at.text_input(key="my_password_again").set_value("much-better-1")
    _click(at, "Change password")
    assert not at.warning
    assert _users(root).verify("admin", "much-better-1") and not _users(root).verify("admin", "password")


def test_user_rules(root):
    users = _users(root)
    for name, password in [("a b", "longenough1"), ("sam", "short"), ("sam", "password"), ("admin", "longenough1")]:
        with pytest.raises(UserError):
            users.create(name, password)
    with pytest.raises(UserError):
        users.delete("admin")


def test_simultaneous_first_visits_and_changes(root):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: _users(root).create(f"user{i}", "longenough1"), range(16)))
    assert len(_users(root).all()) == 17


def test_knowledge_base_states(root):
    cfg = Config()
    assert status.knowledge_base(cfg, root)["state"] == "empty"
    index = root / cfg.paths.vector_dir / "corpus"
    index.mkdir(parents=True)
    (index / "docs.json").write_text(json.dumps([{"id": "1", "text": "x", "metadata": {"source": "notes"}}]))
    kb = status.knowledge_base(cfg, root)
    assert (kb["state"], kb["passages"]) == ("direct", 1)
    cfg.rag.use_mcp = True
    assert status.knowledge_base(cfg, root)["state"] == "mcp_unwired"
    cfg.rag.enabled = False
    assert status.knowledge_base(cfg, root)["state"] == "off"
