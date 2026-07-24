"""Detokenization for report export.

Substitutes real values (IPs, hostnames, credentials, …) back into a draft using
the session's local token map. This is the only place real values re-enter the
output — and it runs entirely locally, after all LLM interaction is done.
"""

from __future__ import annotations

from backseat.pii.tokenizer import PIITokenizer


def detokenize(text: str, token_map: dict[str, str]) -> str:
    """Replace ``[IP_1]`` style placeholders with their real values."""
    return PIITokenizer.detokenize_with(text, token_map)
