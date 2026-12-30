"""End-to-end integration test for the HK-1 -> HK-2 -> HK-3 -> report loop.

Uses a fake provider, stub OCR, and a fake screen so nothing hits the network,
display, or microphone. Verifies:
  * a capture is stored with a saved screenshot and PII-tokenized text,
  * no raw PII is present in the context sent to the provider,
  * the response is queued,
  * an annotation binds to the last capture,
  * the report is generated with real (detokenized) values and embedded evidence.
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
        self.last_system = None
        self.last_messages = None

    def reason(self, system, messages, tools=None, tool_executor=None, max_tool_iters=4):
        self.last_system = system
        self.last_messages = messages
        return LLMResponse(
            text="Host [IP_1] runs Apache 2.4.49 — CVE-2021-41773 applies (T1190). "
                 "Credential [CRED_1] captured; try it for lateral movement.",
            provider=self.name,
            model=self.model,
        )


class FakeScreen:
    def capture(self):
        return Image.new("RGB", (64, 32), (10, 10, 10))  # dark -> will be inverted


class FakeSTT:
    def record_and_transcribe(self, seconds=None):
        return "potential kernel vuln here, come back to this"


def _config(tmp_path: Path) -> Config:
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
    return cfg


def test_full_capture_to_report(tmp_path):
    os.environ["BACKSEAT_STUB_OCR_TEXT"] = (
        "nmap 192.168.1.1 apache 2.4.49 CVE-2021-41773\npassword: hunter2"
    )
    cfg = _config(tmp_path)

    from backseat.app import Application

    app = Application(cfg)
    app.screen = FakeScreen()
    app.provider = FakeProvider()

    app.store.start(target="TestTarget")

    # --- HK-1 capture ---
    app.on_capture()
    session = app.session
    assert len(session.captures) == 1
    cap = session.captures[0]

    # screenshot saved
    assert cap.screenshot_path and Path(cap.screenshot_path).exists()

    # tokenized text scrubs raw PII, keeps reasoning tokens
    assert "192.168.1.1" not in cap.tokenized_text
    assert "hunter2" not in cap.tokenized_text
    assert "[IP_1]" in cap.tokenized_text
    assert "CVE-2021-41773" in cap.tokenized_text  # kept for reasoning

    # token map persisted for later detokenization
    assert session.token_map.get("[IP_1]") == "192.168.1.1"

    # nothing raw was sent to the provider
    outgoing = app.provider.last_system + "\n" + "\n".join(
        m["content"] for m in app.provider.last_messages
    )
    assert "192.168.1.1" not in outgoing
    assert "hunter2" not in outgoing

    # response queued
    assert app._queued is not None
    assert app._queued["capture_index"] == cap.index

    # --- HK-2 speak (TTS disabled -> overlay path, no crash) ---
    app.on_speak()

    # --- HK-3 annotate (binds to last capture) ---
    app.stt = FakeSTT()
    app.on_annotate()
    assert len(session.annotations) == 1
    assert session.annotations[0].capture_index == cap.index
    assert "kernel vuln" in session.annotations[0].transcript

    # --- report (LLM draft falls back offline; deterministic body) ---
    app.on_report()
    report_path = app.store.session_dir / "report.md"
    assert report_path.exists()
    text = report_path.read_text(encoding="utf-8")

    # dual-source: real detokenized values + embedded screenshot evidence
    assert "192.168.1.1" in text        # detokenized from [IP_1]
    assert "hunter2" in text            # detokenized from [CRED_1]
    assert "[IP_1]" not in text         # placeholder fully substituted
    assert "screenshots/" in text       # screenshot embedded as evidence
    assert "CVE-2021-41773" in text
    assert "TestTarget" in text
