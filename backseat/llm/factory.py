"""LLM provider selection from config."""

from __future__ import annotations

from backseat.config import Config
from backseat.llm.base import LLMProvider
from backseat.utils.logging import get_logger

log = get_logger("llm.factory")


def build_llm_provider(cfg: Config) -> LLMProvider:
    """Construct the provider named by ``cfg.llm.provider``."""
    provider = (cfg.llm.provider or "deepseek").lower()

    if provider == "claude":
        from backseat.llm.claude import ClaudeProvider

        c = cfg.llm.claude
        log.info("LLM provider: Claude (%s)", c.model)
        return ClaudeProvider(
            model=c.model,
            api_key=cfg.anthropic_api_key,
            max_tokens=c.max_tokens,
            effort=c.effort,
        )

    if provider == "deepseek":
        from backseat.llm.deepseek import DeepSeekProvider

        d = cfg.llm.deepseek
        log.info("LLM provider: DeepSeek (%s)", d.model)
        return DeepSeekProvider(
            model=d.model,
            api_key=cfg.deepseek_api_key,
            base_url=d.base_url,
            max_tokens=d.max_tokens,
        )

    if provider == "ollama":
        from backseat.llm.ollama import OllamaProvider

        o = cfg.llm.ollama
        log.info("LLM provider: Ollama (%s)", o.model)
        return OllamaProvider(model=o.model, base_url=o.base_url, max_tokens=o.max_tokens)

    raise ValueError(f"Unknown LLM provider: {cfg.llm.provider!r}")
