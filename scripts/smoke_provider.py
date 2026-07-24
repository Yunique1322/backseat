#!/usr/bin/env python
"""Minimal LLM provider smoke test.

Validates that the configured provider + API key work, using a tiny already-
tokenized prompt (no screenshot, no real PII). Run after setting the key:

    # DeepSeek (testing default)
    set DEEPSEEK_API_KEY=...      &&  python scripts/smoke_provider.py
    # Claude (production)         -> set llm.provider: claude in config.yaml
    set ANTHROPIC_API_KEY=...     &&  python scripts/smoke_provider.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backseat.config import Config
from backseat.llm.factory import build_llm_provider
from backseat.llm.prompts import RED_TEAM_SYSTEM


def main() -> int:
    cfg = Config.load()
    provider = build_llm_provider(cfg)
    print(f"Provider: {provider.name} ({provider.model})")

    # A tiny, already-PII-tokenized capture.
    messages = [
        {
            "role": "user",
            "content": "NEW CAPTURE:\nnmap -sV [IP_1]\nOpen: 80/tcp Apache 2.4.49, "
                       "22/tcp OpenSSH 8.2\nWhat should I look at first?",
        }
    ]
    try:
        resp = provider.reason(RED_TEAM_SYSTEM, messages)
    except Exception as exc:
        print(f"\nProvider call FAILED: {exc}")
        print("Check that the API key for this provider is set in the environment / .env.")
        return 1

    print("\n--- response ---")
    print(resp.text or "(empty)")
    if resp.usage:
        print("\nusage:", resp.usage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
