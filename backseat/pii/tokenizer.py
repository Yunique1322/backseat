"""PII tokenization — the layer that makes cloud LLM usage acceptable.

Runs on OCR output **before** any network call. Replaces sensitive identifiers
with stable placeholders (``[IP_1]``, ``[CRED_1]`` …) and keeps a local
``token -> real value`` map so the report generator can substitute real values
back in at export time. Real values never leave the machine.

The tokenizer is **session-scoped and stateful**: the same real value always
maps to the same token across every capture in a session (so the LLM recognizes
recurring hosts/IPs), and numbering continues as new values appear. Restore a
prior session's map with :meth:`seed`.
"""

from __future__ import annotations

import re
from typing import Iterable

from backseat.pii.patterns import Pattern, build_patterns, CATEGORY_ALIASES, TOKEN_RE

# Public type alias: token -> real value.
TokenMap = dict


class PIITokenizer:
    """Stateful, session-wide PII tokenizer."""

    def __init__(self, categories: Iterable[str] | None = None) -> None:
        all_patterns = build_patterns()
        if categories is None:
            self._patterns: list[Pattern] = all_patterns
        else:
            wanted: set[str] = set()
            for c in categories:
                wanted |= CATEGORY_ALIASES.get(c, {c})
            self._patterns = [p for p in all_patterns if p.category in wanted]

        # token -> real value  (what gets persisted for detokenization)
        self._token_to_value: dict[str, str] = {}
        # real value -> token  (stability: one token per value)
        self._value_to_token: dict[str, str] = {}
        # per-prefix counters
        self._counters: dict[str, int] = {}

    # -- state ------------------------------------------------------------
    @property
    def token_map(self) -> dict[str, str]:
        """Copy of the ``token -> real value`` map."""
        return dict(self._token_to_value)

    def seed(self, token_map: dict[str, str]) -> None:
        """Restore a previously-persisted token map (continues numbering)."""
        for token, value in token_map.items():
            self._token_to_value[token] = value
            self._value_to_token[value] = token
            m = re.match(r"\[([A-Z]+)_(\d+)\]", token)
            if m:
                prefix, n = m.group(1), int(m.group(2))
                self._counters[prefix] = max(self._counters.get(prefix, 0), n)

    # -- core -------------------------------------------------------------
    def _token_for(self, prefix: str, value: str) -> str:
        existing = self._value_to_token.get(value)
        if existing is not None:
            return existing
        self._counters[prefix] = self._counters.get(prefix, 0) + 1
        token = f"[{prefix}_{self._counters[prefix]}]"
        self._token_to_value[token] = value
        self._value_to_token[value] = token
        return token

    def tokenize(self, text: str) -> str:
        """Return ``text`` with all matched PII replaced by stable tokens.

        Updates the internal token map as a side effect.
        """
        if not text:
            return text
        result = text
        for pat in self._patterns:
            result = self._apply(pat, result)
        return result

    def mask(self, text: str) -> str:
        """Tokenize ``text``, then also replace any value already seen this session.

        For text that isn't from the screen (such as notes), where a known value can
        appear without the surrounding label that the patterns look for.
        """
        known = sorted(self._value_to_token, key=len, reverse=True)
        parts = re.split(f"({TOKEN_RE.pattern})", self.tokenize(text))
        if known:
            values = re.compile("|".join(map(re.escape, known)))
            parts = [p if TOKEN_RE.fullmatch(p) else values.sub(lambda m: self._value_to_token[m.group(0)], p)
                     for p in parts]
        return "".join(parts)

    def _apply(self, pat: Pattern, text: str) -> str:
        def _repl(m: re.Match) -> str:
            if pat.validate is not None and not pat.validate(m):
                return m.group(0)
            value = m.group(pat.value_group)
            if not value or TOKEN_RE.fullmatch(value):
                return m.group(0)  # don't tokenize an already-inserted token
            token = self._token_for(pat.prefix, value)
            if pat.value_group == 0:
                return token
            # Replace only the captured value inside the full match.
            full = m.group(0)
            start = m.start(pat.value_group) - m.start(0)
            end = m.end(pat.value_group) - m.start(0)
            return full[:start] + token + full[end:]

        return pat.regex.sub(_repl, text)

    # -- detokenization ---------------------------------------------------
    def detokenize(self, text: str) -> str:
        """Substitute real values back in using this tokenizer's map."""
        return self.detokenize_with(text, self._token_to_value)

    @staticmethod
    def detokenize_with(text: str, token_map: dict[str, str]) -> str:
        """Substitute real values back in using an explicit token map."""
        if not text or not token_map:
            return text
        # Replace longest tokens first (defensive; brackets already disambiguate).
        for token in sorted(token_map, key=len, reverse=True):
            text = text.replace(token, token_map[token])
        return text

    # -- verification -----------------------------------------------------
    def contains_known_pii(self, text: str) -> list[str]:
        """Return any *real* values from the map that still appear in ``text``.

        Used by the capture path to assert nothing un-tokenized is transmitted.
        """
        return [v for v in self._value_to_token if v and v in text]
