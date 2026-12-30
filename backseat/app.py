"""Application orchestrator.

Wires the three hotkeys (and the web UI) to the capture / speak / annotate flow
and owns the engagement lifecycle. The capture flow (HK-1) is:

    screenshot -> preprocess -> local OCR -> PII tokenize -> session store
    -> build context window (summary + retrieval + last-N) -> LLM reason
    -> store response + embed into memory -> queue for HK-2

HK-2 speaks the queued response (Kokoro). HK-3 records a spoken note (Whisper)
and binds it to the last capture. A report action triggers dual-source report
generation.

The same handlers back both the global hotkeys and the web UI. Slow work runs in
background threads so nothing blocks; session mutations are guarded by a lock. A
hard PII guard aborts any LLM call if a real value from the token map is detected
in the outgoing context.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Callable

from backseat.config import Config
from backseat.capture.preprocess import normalize_for_ocr
from backseat.capture.screenshot import ScreenCapture
from backseat.context.session_memory import SessionMemory
from backseat.context.summary import RollingSummary
from backseat.context.vector_store import VectorStore, build_embedding_fn
from backseat.context.window_builder import ContextWindowBuilder
from backseat.hotkeys import HotkeyListener
from backseat.llm.factory import build_llm_provider
from backseat.ocr.factory import build_ocr_engine
from backseat.pii.tokenizer import PIITokenizer
from backseat.report.detokenize import detokenize
from backseat.session.store import SessionStore
from backseat.utils.logging import get_logger, setup_logging
from backseat.workspace import publish_report, write_context

log = get_logger("app")


class Application:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        setup_logging(cfg.logging.level, cfg.logging.file, cfg.paths.data_dir)
        cfg.ensure_dirs()

        # Core components
        self.store = SessionStore(cfg.paths.sessions_dir)
        self.tokenizer = PIITokenizer(cfg.pii.categories if cfg.pii.enabled else [])
        if not cfg.pii.enabled:
            log.critical("PII tokenization is DISABLED - raw values may be transmitted!")

        self.screen = ScreenCapture(monitor=cfg.capture.monitor, region=cfg.capture.region)
        self.ocr = build_ocr_engine(cfg.ocr)
        self.provider = build_llm_provider(cfg)

        fn, dim = build_embedding_fn(cfg.context.embeddings.backend, cfg.context.embeddings.model)
        self.memory = SessionMemory(VectorStore(fn, dim))
        self.window_builder = ContextWindowBuilder(cfg.context)
        self.summary = RollingSummary(cfg.context.summary_refresh_every)

        self.retriever = None
        self._build_retriever()

        self.tts = None
        self.stt = None
        self._build_voice()

        self.overlay = _build_overlay(cfg.paths.data_dir)

        self._lock = threading.Lock()
        self._queued: dict | None = None  # {"capture_index": int, "text": str}
        self._hotkeys: HotkeyListener | None = None

    # -- component (re)builders ------------------------------------------
    def _build_retriever(self) -> None:
        self.retriever = None
        if self.cfg.rag.enabled:
            try:
                from backseat.mcp.retrieval import RAGRetriever
                self.retriever = RAGRetriever.from_config(self.cfg)
                self.retriever.sync_in_background()
                if self.retriever.is_empty:
                    log.info("Knowledge base is empty - upload files or choose Obsidian vaults in the control panel.")
            except Exception as exc:
                log.warning("RAG retriever unavailable: %s", exc)

    def _build_voice(self) -> None:
        self.tts = None
        if self.cfg.tts.enabled:
            from backseat.tts.kokoro import KokoroTTS
            self.tts = KokoroTTS(self.cfg.tts.voice, self.cfg.tts.speed)
        self.stt = None
        if self.cfg.stt.enabled:
            from backseat.stt.whisper import WhisperSTT
            self.stt = WhisperSTT(self.cfg.stt.model, self.cfg.stt.device)

    # -- lifecycle --------------------------------------------------------
    @property
    def session(self):
        return self.store.session

    def begin(self, target: str | None = None, with_hotkeys: bool = True) -> None:
        """Start a session (and optionally the global hotkeys). Non-blocking."""
        self.store.start(target=target)
        log.info(
            "Backseat ready. provider=%s(%s) ocr=%s rag=%s",
            self.provider.name, self.provider.model, self.ocr.name,
            "on" if self.retriever and not self.retriever.is_empty else "off/empty",
        )
        if with_hotkeys:
            self.start_hotkeys()

    def start_hotkeys(self) -> None:
        """Register global hotkeys (best-effort; failure doesn't stop the app)."""
        hk = self.cfg.hotkeys
        bindings: dict[str, Callable[[], None]] = {
            hk.capture: self._async(self.on_capture),
            hk.speak: self._async(self.on_speak),
            hk.annotate: self._async(self.on_annotate),
            hk.report: self._async(self.on_report),
        }
        try:
            self._hotkeys = HotkeyListener(bindings)
            self._hotkeys.start()
        except Exception as exc:
            log.warning("Global hotkeys unavailable: %s", exc)
            self._hotkeys = None

    def start(self, target: str | None = None) -> None:
        """Blocking console mode: session + hotkeys, then wait."""
        self.begin(target, with_hotkeys=True)
        self._print_banner()
        try:
            if self._hotkeys is not None:
                self._hotkeys.join()
            else:
                # No hotkeys available; idle until interrupted.
                threading.Event().wait()
        except KeyboardInterrupt:
            self.shutdown()

    def shutdown(self) -> None:
        log.info("Shutting down; saving session.")
        with self._lock:
            if self.store.session is not None:
                self.store.save()
        if self._hotkeys:
            self._hotkeys.stop()

    def _print_banner(self) -> None:
        hk = self.cfg.hotkeys
        print(
            "\nBackseat is running (Red Team Edition).\n"
            f"  {hk.capture}  capture + reason (HK-1)\n"
            f"  {hk.speak}  speak response (HK-2)\n"
            f"  {hk.annotate}  annotate last capture (HK-3)\n"
            f"  {hk.report}  generate report\n"
            "  Ctrl+C in this terminal to stop.\n"
        )

    # -- HK-1: capture ----------------------------------------------------
    def on_capture(self) -> None:
        cfg = self.cfg
        try:
            image = self.screen.capture()
        except Exception as exc:
            log.error("Screenshot failed: %s", exc)
            return

        norm, inverted = normalize_for_ocr(
            image, cfg.ocr.dark_terminal_inversion, cfg.ocr.luminance_threshold
        )
        try:
            ocr_result = self.ocr.extract(norm)
        except Exception as exc:
            log.error("OCR failed: %s", exc)
            ocr_result = None
        raw_text = ocr_result.text if ocr_result else ""
        tokenized = self.tokenizer.tokenize(raw_text) if cfg.pii.enabled else raw_text

        with self._lock:
            cap = self.store.add_capture(
                image, raw_text, tokenized,
                ocr_engine=self.ocr.name, dark_inverted=inverted,
            )
            self.store.update_token_map(self.tokenizer.token_map)
            self.store.save()
        log.info("Captured #%d (%d chars OCR, engine=%s, inverted=%s)",
                 cap.index, len(raw_text), self.ocr.name, inverted)

        # RAG context (injection mode) for any provider.
        rag_context = None
        if self.retriever and not cfg.rag.use_mcp:
            self.retriever.sync_in_background(wait=2)  # usually instant; never holds up a capture for long
        if self.retriever and not self.retriever.is_empty and not cfg.rag.use_mcp:
            rag_context = self.retriever.context_for(tokenized, top_k=cfg.context.retrieval_top_k) or None
            if rag_context and cfg.pii.enabled:
                # Notes can repeat values from the screen, which the guard below would block.
                rag_context = self.tokenizer.mask(rag_context)
                with self._lock:
                    self.store.update_token_map(self.tokenizer.token_map)

        system, messages = self.window_builder.build(self.session, self.memory, cap, rag_context)

        # HARD PII GUARD: never transmit a real value from the token map.
        if cfg.pii.enabled:
            outgoing = system + "\n" + "\n".join(m["content"] for m in messages)
            leaks = self.tokenizer.contains_known_pii(outgoing)
            if leaks:
                log.critical("Aborting LLM call - raw PII in outgoing context: %s", leaks[:3])
                return

        try:
            resp = self.provider.reason(system, messages)
        except Exception as exc:
            log.error("LLM call failed: %s", exc)
            self.overlay.note(f"LLM call failed: {exc}")
            return

        with self._lock:
            self.store.add_response(cap.index, resp.text, resp.provider, resp.model)
            self.memory.add_capture(cap)
            self.memory.add_response(cap.index, resp.text)
            self.summary.maybe_refresh(self.provider, self.session)
            self.store.set_rolling_summary(self.session.rolling_summary)
            self.store.save()
            self._write_context()

        self._queued = {"capture_index": cap.index, "text": resp.text}
        self.overlay.show(f"[#{cap.index}] {resp.text}")
        log.info("Response queued for capture #%d (press %s to hear it).",
                 cap.index, self.cfg.hotkeys.speak)

    # -- HK-2: speak ------------------------------------------------------
    def on_speak(self) -> None:
        q = self._queued
        if not q:
            log.info("Nothing queued to speak yet.")
            return
        if self.tts is None:
            self.overlay.show(q["text"])
            log.info("TTS disabled; response shown on overlay instead.")
            return
        spoke = self.tts.speak(q["text"])
        if spoke:
            with self._lock:
                self.store.mark_spoken(q["capture_index"])
                self.store.save()
        else:
            self.overlay.show(q["text"])
            log.info("TTS unavailable; response shown on overlay instead.")

    # -- HK-3: annotate ---------------------------------------------------
    def on_annotate(self) -> None:
        last = self.session.last_capture if self.session else None
        if last is None:
            log.info("No capture to annotate yet.")
            return
        if self.stt is None:
            log.info("STT disabled; cannot record annotation.")
            return
        transcript = self.stt.record_and_transcribe()
        if not transcript:
            log.info("No annotation transcribed.")
            return
        self._store_annotation(last.index, transcript)

    def add_typed_annotation(self, text: str) -> bool:
        """Add a typed note to the last capture (used by the web UI)."""
        last = self.session.last_capture if self.session else None
        if last is None or not text.strip():
            return False
        self._store_annotation(last.index, text.strip())
        return True

    def _store_annotation(self, capture_index: int, transcript: str) -> None:
        with self._lock:
            ann = self.store.add_annotation(capture_index, transcript)
            self.memory.add_annotation(ann)
            self.store.save()
            self._write_context()
        self.overlay.note(f"Note -> capture #{capture_index}: {transcript}")
        log.info("Annotation bound to capture #%d: %s", capture_index, transcript)

    def _write_context(self) -> None:
        try:
            write_context(self.cfg.paths.workspace_dir, self.session)
        except OSError as exc:  # e.g. the file is open in another program
            log.warning("Could not write the context file: %s", exc)

    # -- report -----------------------------------------------------------
    def on_report(self) -> Path | None:
        from backseat.report.generator import ReportGenerator

        if self.session is None or not self.session.captures:
            log.info("No captures yet - nothing to report.")
            return None
        gen = ReportGenerator(self.cfg)
        with self._lock:
            path = gen.generate(self.session, self.store.session_dir)
        try:
            publish_report(self.cfg.paths.workspace_dir, self.session, path)
        except OSError as exc:
            log.warning("Could not copy the report to the workspace: %s", exc)
        log.info("Report written: %s", path)
        self.overlay.note(f"Report written: {path}")
        return path

    def latest_report(self) -> Path | None:
        if self.session is None:
            return None
        for name in ("report.html", "report.md"):
            p = self.store.session_dir / name
            if p.exists():
                return p
        return None

    # -- web-facing triggers (non-blocking) ------------------------------
    def trigger_capture(self) -> None:
        self._async(self.on_capture)()

    def trigger_speak(self) -> None:
        self._async(self.on_speak)()

    def trigger_record_annotation(self) -> None:
        self._async(self.on_annotate)()

    def trigger_report(self) -> None:
        self._async(self.on_report)()

    # -- web-facing state / settings -------------------------------------
    def state_dict(self) -> dict[str, Any]:
        """Serializable UI state. Analysis/notes are detokenized for display."""
        with self._lock:
            s = self.session
            if s is None:
                return {"running": False}
            tmap = s.token_map

            def dt(text: str) -> str:
                return detokenize(text or "", tmap)

            captures = []
            for c in s.captures:
                resp = s.response_for(c.index)
                captures.append({
                    "index": c.index,
                    "timestamp": c.timestamp,
                    "ocr_engine": c.ocr_engine,
                    "dark_inverted": c.dark_inverted,
                    "screenshot": f"/api/screenshot/{c.index}" if c.screenshot_path else None,
                    "analysis": dt(resp.text) if resp else None,
                    "spoken": bool(resp.spoken) if resp else False,
                    "annotations": [dt(a.transcript) for a in s.annotations_for(c.index)],
                    "ocr_preview": dt(c.tokenized_text)[:400],
                })
            queued = None
            if self._queued:
                queued = {
                    "capture_index": self._queued["capture_index"],
                    "text": dt(self._queued["text"]),
                }
            return {
                "running": True,
                "session_id": s.session_id,
                "target": s.target,
                "started_at": s.started_at,
                "provider": self.provider.name,
                "model": self.provider.model,
                "ocr": self.ocr.name,
                "rag": bool(self.retriever and not self.retriever.is_empty),
                "tts_enabled": self.tts is not None,
                "stt_enabled": self.stt is not None,
                "pii_enabled": self.cfg.pii.enabled,
                "summary": s.rolling_summary,
                "capture_count": len(s.captures),
                "captures": captures,
                "queued": queued,
                "has_report": self.latest_report() is not None,
            }

    def settings_dict(self) -> dict[str, Any]:
        c = self.cfg
        return {
            "provider": c.llm.provider,
            "claude_model": c.llm.claude.model,
            "deepseek_model": c.llm.deepseek.model,
            "ollama_model": c.llm.ollama.model,
            "ocr_engine": c.ocr.engine,
            "tts_enabled": c.tts.enabled,
            "stt_enabled": c.stt.enabled,
            "rag_enabled": c.rag.enabled,
            "anthropic_key_set": bool(c.anthropic_api_key),
            "deepseek_key_set": bool(c.deepseek_api_key),
            "hotkeys": {
                "capture": c.hotkeys.capture,
                "speak": c.hotkeys.speak,
                "annotate": c.hotkeys.annotate,
                "report": c.hotkeys.report,
            },
        }

    def update_settings(self, data: dict[str, Any], config_path: str = "config.yaml") -> None:
        """Apply settings from the UI: update config, persist, rebuild components."""
        c = self.cfg
        if "provider" in data:
            c.llm.provider = str(data["provider"])
        if "claude_model" in data:
            c.llm.claude.model = str(data["claude_model"])
        if "deepseek_model" in data:
            c.llm.deepseek.model = str(data["deepseek_model"])
        if "ollama_model" in data:
            c.llm.ollama.model = str(data["ollama_model"])
        if "ocr_engine" in data:
            c.ocr.engine = str(data["ocr_engine"])
        if "tts_enabled" in data:
            c.tts.enabled = bool(data["tts_enabled"])
        if "stt_enabled" in data:
            c.stt.enabled = bool(data["stt_enabled"])
        if "rag_enabled" in data:
            c.rag.enabled = bool(data["rag_enabled"])

        # Secrets -> environment + .env (never persisted to config.yaml).
        if data.get("anthropic_api_key"):
            _set_env("ANTHROPIC_API_KEY", str(data["anthropic_api_key"]))
        if data.get("deepseek_api_key"):
            _set_env("DEEPSEEK_API_KEY", str(data["deepseek_api_key"]))

        try:
            c.save(config_path)
        except Exception as exc:  # pragma: no cover
            log.warning("Could not persist config: %s", exc)

        # Rebuild affected components.
        self.provider = build_llm_provider(c)
        self.ocr = build_ocr_engine(c.ocr)
        self._build_voice()
        self._build_retriever()
        log.info("Settings updated; provider=%s(%s).", self.provider.name, self.provider.model)

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _async(fn: Callable[[], None]) -> Callable[[], None]:
        def _launch() -> None:
            threading.Thread(target=fn, daemon=True).start()
        return _launch


def _set_env(key: str, value: str) -> None:
    os.environ[key] = value
    try:
        from dotenv import set_key
        Path(".env").touch(exist_ok=True)
        set_key(".env", key, value)
    except Exception as exc:  # pragma: no cover
        log.debug("Could not write %s to .env: %s", key, exc)


def _build_overlay(data_dir: str):
    try:
        from backseat.ui.overlay import Overlay
        return Overlay(data_dir)
    except Exception:  # pragma: no cover
        class _NullOverlay:
            def show(self, text: str) -> None:
                log.info("[overlay] %s", text)

            def note(self, text: str) -> None:
                log.info("[overlay] %s", text)

        return _NullOverlay()
