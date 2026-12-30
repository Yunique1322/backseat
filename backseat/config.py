"""Configuration loading.

Reads ``config.yaml`` (falling back to built-in defaults) into typed dataclasses,
and loads secrets from the environment (``.env`` supported via python-dotenv).

Secrets are **never** read from the YAML — only from environment variables.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

try:  # optional; app still works if python-dotenv isn't installed
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    def load_dotenv(*_a, **_k):  # type: ignore
        return False

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None  # type: ignore


# --------------------------------------------------------------------------- #
# Sub-configs
# --------------------------------------------------------------------------- #
@dataclass
class AppCfg:
    name: str = "Backseat"
    edition: str = "red"


@dataclass
class HotkeysCfg:
    capture: str = "<ctrl>+<alt>+1"
    speak: str = "<ctrl>+<alt>+2"
    annotate: str = "<ctrl>+<alt>+3"
    report: str = "<ctrl>+<alt>+0"


@dataclass
class CaptureCfg:
    region: list[int] | None = None
    monitor: int = 1


@dataclass
class OCRCfg:
    engine: str = "auto"                # auto | paddleocr_vl | surya
    min_vram_gb_for_gpu: float = 3.0
    dark_terminal_inversion: bool = True
    luminance_threshold: int = 128
    languages: list[str] = field(default_factory=lambda: ["en"])


@dataclass
class PIICfg:
    enabled: bool = True
    categories: list[str] = field(
        default_factory=lambda: [
            "ip", "ipv6", "email", "hostname", "credential",
            "api_key", "path", "mac", "hash", "phone",
        ]
    )
    review_before_first_call: bool = False


@dataclass
class ClaudeCfg:
    model: str = "claude-opus-5-5"
    effort: str = "high"
    max_tokens: int = 16000


@dataclass
class DeepSeekCfg:
    model: str = "deepseek-flash"
    base_url: str = "https://api.deepseek.com"
    max_tokens: int = 16000


@dataclass
class OllamaCfg:
    model: str = "llama3.1:8b"
    base_url: str = "http://localhost:11434"
    max_tokens: int = 4000


@dataclass
class LLMCfg:
    provider: str = "deepseek"         # deepseek | claude | ollama
    claude: ClaudeCfg = field(default_factory=ClaudeCfg)
    deepseek: DeepSeekCfg = field(default_factory=DeepSeekCfg)
    ollama: OllamaCfg = field(default_factory=OllamaCfg)


@dataclass
class EmbeddingsCfg:
    backend: str = "sentence_transformers"   # sentence_transformers | hash
    model: str = "all-MiniLM-L6-v2"


@dataclass
class ContextCfg:
    last_n_verbatim: int = 10
    retrieval_top_k: int = 6
    summary_refresh_every: int = 5
    max_context_tokens: int = 60000
    embeddings: EmbeddingsCfg = field(default_factory=EmbeddingsCfg)


@dataclass
class RAGCfg:
    enabled: bool = True
    use_mcp: bool = False
    sources: list[str] = field(
        default_factory=lambda: ["mitre", "hacktricks", "nvd", "owasp", "exploitdb", "notes"]
    )
    obsidian_vaults: list[str] = field(default_factory=list)  # vault folders, read-only


@dataclass
class TTSCfg:
    enabled: bool = True
    voice: str = "af_heart"
    speed: float = 1.0


@dataclass
class STTCfg:
    enabled: bool = True
    model: str = "base.en"
    device: str = "auto"


@dataclass
class ReportCfg:
    format: str = "markdown"
    detokenize: bool = True
    embed_screenshots: bool = True


@dataclass
class PathsCfg:
    data_dir: str = "data"
    sessions_dir: str = "data/sessions"
    corpus_dir: str = "data/corpus"
    vector_dir: str = "data/vector"
    library_dir: str = "data/library"      # uploads: Backseat only reads these
    workspace_dir: str = "data/workspace"  # context and reports Backseat writes


@dataclass
class LoggingCfg:
    level: str = "INFO"
    file: str = "backseat.log"


@dataclass
class Config:
    app: AppCfg = field(default_factory=AppCfg)
    hotkeys: HotkeysCfg = field(default_factory=HotkeysCfg)
    capture: CaptureCfg = field(default_factory=CaptureCfg)
    ocr: OCRCfg = field(default_factory=OCRCfg)
    pii: PIICfg = field(default_factory=PIICfg)
    llm: LLMCfg = field(default_factory=LLMCfg)
    context: ContextCfg = field(default_factory=ContextCfg)
    rag: RAGCfg = field(default_factory=RAGCfg)
    tts: TTSCfg = field(default_factory=TTSCfg)
    stt: STTCfg = field(default_factory=STTCfg)
    report: ReportCfg = field(default_factory=ReportCfg)
    paths: PathsCfg = field(default_factory=PathsCfg)
    logging: LoggingCfg = field(default_factory=LoggingCfg)

    # -- API keys (from environment only) --------------------------------
    @property
    def anthropic_api_key(self) -> str | None:
        return os.environ.get("ANTHROPIC_API_KEY") or None

    @property
    def deepseek_api_key(self) -> str | None:
        return os.environ.get("DEEPSEEK_API_KEY") or None

    @property
    def openai_api_key(self) -> str | None:
        return os.environ.get("OPENAI_API_KEY") or None

    @property
    def nvd_api_key(self) -> str | None:
        return os.environ.get("NVD_API_KEY") or None

    # -- construction ----------------------------------------------------
    @classmethod
    def load(cls, path: str | Path = "config.yaml") -> "Config":
        """Load config from YAML (if present) merged over defaults, plus .env."""
        load_dotenv()  # populate os.environ from a local .env if present
        data: dict[str, Any] = {}
        p = Path(path)
        if p.exists() and yaml is not None:
            with p.open("r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
        return _build_dataclass(cls, data)

    def ensure_dirs(self) -> None:
        """Create the runtime data directories if they don't exist."""
        for d in (
            self.paths.data_dir,
            self.paths.sessions_dir,
            self.paths.corpus_dir,
            self.paths.vector_dir,
            self.paths.library_dir,
            self.paths.workspace_dir,
        ):
            Path(d).mkdir(parents=True, exist_ok=True)

    def to_yaml_dict(self) -> dict[str, Any]:
        """Serializable config (secrets are properties, not fields — excluded)."""
        return asdict(self)

    def save(self, path: str | Path = "config.yaml") -> None:
        """Persist the current config to YAML (no secrets)."""
        if yaml is None:  # pragma: no cover
            raise RuntimeError("PyYAML is required to save config.")
        with Path(path).open("w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_yaml_dict(), fh, sort_keys=False, allow_unicode=True)


def _build_dataclass(dc_type: type, data: dict[str, Any] | None):
    """Recursively build a (possibly nested) dataclass from a plain dict.

    Unknown keys are ignored; missing keys use the dataclass default.
    """
    if not is_dataclass(dc_type):
        return data
    data = data or {}
    # Resolve string annotations (this module uses ``from __future__ import
    # annotations``) so nested dataclasses are detectable.
    hints = get_type_hints(dc_type)
    kwargs: dict[str, Any] = {}
    for f in fields(dc_type):
        if f.name not in data:
            continue  # use default
        value = data[f.name]
        ftype = hints.get(f.name, f.type)
        if is_dataclass(ftype) and isinstance(value, dict):
            kwargs[f.name] = _build_dataclass(ftype, value)
        else:
            kwargs[f.name] = value
    return dc_type(**kwargs)
