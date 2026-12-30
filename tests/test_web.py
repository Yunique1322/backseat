"""Web layer integration tests using Flask's test client.

Fake provider + stub OCR + fake screen; no real server, network, or display.
"""

import os
from pathlib import Path

from PIL import Image

from backseat.config import Config
from backseat.llm.base import LLMProvider, LLMResponse


class FakeProvider(LLMProvider):
    name = "fake"

    def __init__(self):
        super().__init__(model="fake-1", max_tokens=100)

    def reason(self, system, messages, tools=None, tool_executor=None, max_tool_iters=4):
        return LLMResponse(
            text="Host [IP_1] runs Apache 2.4.49 (CVE-2021-41773, T1190).",
            provider=self.name, model=self.model,
        )


class FakeScreen:
    def capture(self):
        return Image.new("RGB", (48, 24), (12, 12, 12))


def _app(tmp_path: Path):
    os.environ["BACKSEAT_STUB_OCR_TEXT"] = "nmap 192.168.1.1 apache 2.4.49 CVE-2021-41773"
    cfg = Config()
    cfg.ocr.engine = "stub"
    cfg.context.embeddings.backend = "hash"
    cfg.rag.enabled = False
    cfg.tts.enabled = False
    cfg.stt.enabled = False
    cfg.paths.data_dir = str(tmp_path)
    cfg.paths.sessions_dir = str(tmp_path / "sessions")
    cfg.paths.corpus_dir = str(tmp_path / "corpus")
    cfg.paths.library_dir = str(tmp_path / "library")
    cfg.paths.workspace_dir = str(tmp_path / "workspace")
    cfg.paths.vector_dir = str(tmp_path / "vector")
    cfg.logging.file = None

    from backseat.app import Application
    from backseat.web.server import create_app

    app_obj = Application(cfg)
    app_obj.screen = FakeScreen()
    app_obj.provider = FakeProvider()
    app_obj.begin(target="WebTarget", with_hotkeys=False)
    return app_obj, create_app(app_obj).test_client()


def test_state_capture_annotate_report(tmp_path):
    app_obj, client = _app(tmp_path)

    # initial state
    st = client.get("/api/state").get_json()
    assert st["running"] is True
    assert st["capture_count"] == 0
    assert st["target"] == "WebTarget"

    # capture (call handler directly for deterministic timing)
    app_obj.on_capture()
    st = client.get("/api/state").get_json()
    assert st["capture_count"] == 1
    cap = st["captures"][0]
    assert cap["screenshot"] == "/api/screenshot/1"
    assert "192.168.1.1" in cap["analysis"]      # detokenized for display
    assert "[IP_1]" not in cap["analysis"]
    assert st["queued"]["capture_index"] == 1

    # screenshot endpoint serves the PNG
    r = client.get("/api/screenshot/1")
    assert r.status_code == 200
    assert r.mimetype == "image/png"

    # typed annotation via API binds to last capture
    r = client.post("/api/annotate", json={"text": "kernel vuln note"})
    assert r.get_json()["ok"] is True
    st = client.get("/api/state").get_json()
    assert "kernel vuln note" in st["captures"][0]["annotations"]

    # report generation + view endpoint
    app_obj.on_report()
    st = client.get("/api/state").get_json()
    assert st["has_report"] is True
    r = client.get("/api/report/view")
    assert r.status_code == 200
    assert b"192.168.1.1" in r.data  # detokenized real value in the report

    # capture endpoint wiring returns ok (async trigger)
    assert client.post("/api/capture").get_json()["ok"] is True


def test_settings_endpoint(tmp_path, monkeypatch):
    app_obj, client = _app(tmp_path)
    monkeypatch.chdir(tmp_path)  # keep config.yaml/.env writes out of the repo

    s = client.get("/api/settings").get_json()
    assert s["provider"] == "deepseek"

    r = client.post("/api/settings", json={"provider": "deepseek", "deepseek_model": "deepseek-v4-pro"})
    out = r.get_json()
    assert out["deepseek_model"] == "deepseek-v4-pro"
    # provider rebuilt with the new model
    assert app_obj.provider.model == "deepseek-v4-pro"
    assert (tmp_path / "config.yaml").exists()
