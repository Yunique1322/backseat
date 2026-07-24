"""Regex patterns for the PII tokenization pipeline.

Each :class:`Pattern` names a category, the token prefix it produces (e.g. ``IP``
-> ``[IP_1]``), the compiled regex, and which capture group holds the sensitive
value (``0`` = the whole match). An optional ``validate`` callable can reject a
match (used to keep filenames out of the hostname category).

**Ordering matters** — patterns are applied in list order. More specific / greedy
categories run first so their pieces aren't caught by later ones (e.g. whole home
paths before their filename tails, emails before bare FQDNs, MAC before IPv6).

Deliberately **NOT** tokenized (needed for LLM reasoning): CVE IDs
(``CVE-2024-41773``), MITRE technique IDs (``T1078``, ``T1110.003``), tool and
protocol names (``nmap``, ``Mimikatz``, ``SMB``, ``RDP``). No pattern targets them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

# Existing-token guard: never let a value pattern re-capture a token we inserted.
TOKEN_RE = re.compile(r"\[[A-Z]+_\d+\]")

# Final-label blocklist so the hostname/FQDN pattern doesn't tokenize filenames.
_FILE_EXTENSIONS = {
    "yaml", "yml", "py", "txt", "json", "md", "sh", "exe", "dll", "conf", "cfg",
    "log", "ini", "xml", "html", "htm", "js", "css", "csv", "png", "jpg", "jpeg",
    "gif", "pdf", "zip", "tar", "gz", "bak", "tmp", "so", "bin", "db", "sql",
    "php", "asp", "aspx", "jsp", "rb", "go", "rs", "c", "cpp", "h", "java",
}


@dataclass
class Pattern:
    category: str
    prefix: str
    regex: re.Pattern
    value_group: int = 0
    validate: Callable[[re.Match], bool] | None = None


def _hostname_ok(m: re.Match) -> bool:
    """Reject FQDN matches whose final label is a common file extension."""
    text = m.group(0)
    last = text.rsplit(".", 1)[-1].lower()
    return last not in _FILE_EXTENSIONS


# --------------------------------------------------------------------------- #
# Pattern definitions, in application order.
# --------------------------------------------------------------------------- #
def build_patterns() -> list[Pattern]:
    return [
        # 1. API keys / bearer tokens with recognizable formats.
        Pattern("api_key", "KEY", re.compile(
            r"\bAKIA[0-9A-Z]{16}\b"                       # AWS access key id
            r"|\bgh[pousr]_[A-Za-z0-9]{20,}\b"           # GitHub tokens
            r"|\bxox[baprs]-[A-Za-z0-9-]{10,}\b"         # Slack tokens
            r"|\bAIza[0-9A-Za-z\-_]{35}\b"               # Google API key
            r"|\b(?:sk|pk|rk)-[A-Za-z0-9]{16,}\b"        # Stripe/OpenAI-style
            r"|\beyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\b"  # JWT
        )),

        # 2. Credentials after a label. Capture only the value (group 1), and
        #    refuse to re-capture an already-inserted token.
        Pattern("credential", "CRED", re.compile(
            r"(?i)(?:password|passwd|pwd|secret|token|auth|api[_-]?key|bearer)"
            r"\s*[:=]\s*(?!\[[A-Z]+_\d+\])(\S+)"
        ), value_group=1),

        # 3. Email addresses.
        Pattern("email", "EMAIL", re.compile(
            r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
        )),

        # 4. File paths that include a username (home directories). Whole path.
        Pattern("path", "PATH", re.compile(
            r"[A-Za-z]:\\Users\\[^\\/:*?\"<>|\s]+(?:\\[^\s]*)?"   # Windows C:\Users\x\...
            r"|/home/[^/\s]+(?:/\S*)?"                            # /home/x/...
            r"|/Users/[^/\s]+(?:/\S*)?"                           # macOS /Users/x/...
            r"|/root(?:/\S*)?"                                    # /root/...
        )),

        # 5. MAC addresses (before IPv6, which can otherwise match colonized hex).
        Pattern("mac", "MAC", re.compile(
            r"\b(?:[0-9A-Fa-f]{2}[:\-]){5}[0-9A-Fa-f]{2}\b"
        )),

        # 6. Hashes: MD5 (32), SHA1 (40), SHA256 (64) hex strings.
        Pattern("hash", "HASH", re.compile(
            r"\b[0-9a-fA-F]{64}\b|\b[0-9a-fA-F]{40}\b|\b[0-9a-fA-F]{32}\b"
        )),

        # 7. IPv6 addresses (comprehensive, incl. :: compression).
        Pattern("ipv6", "IP", re.compile(
            r"(?<![:.\w])(?:"
            r"(?:[A-Fa-f0-9]{1,4}:){7}[A-Fa-f0-9]{1,4}"
            r"|(?:[A-Fa-f0-9]{1,4}:){1,7}:"
            r"|(?:[A-Fa-f0-9]{1,4}:){1,6}:[A-Fa-f0-9]{1,4}"
            r"|(?:[A-Fa-f0-9]{1,4}:){1,5}(?::[A-Fa-f0-9]{1,4}){1,2}"
            r"|(?:[A-Fa-f0-9]{1,4}:){1,4}(?::[A-Fa-f0-9]{1,4}){1,3}"
            r"|(?:[A-Fa-f0-9]{1,4}:){1,3}(?::[A-Fa-f0-9]{1,4}){1,4}"
            r"|(?:[A-Fa-f0-9]{1,4}:){1,2}(?::[A-Fa-f0-9]{1,4}){1,5}"
            r"|[A-Fa-f0-9]{1,4}:(?::[A-Fa-f0-9]{1,4}){1,6}"
            r"|:(?:(?::[A-Fa-f0-9]{1,4}){1,7}|:)"
            r")(?![:.\w])"
        )),

        # 8. IPv4 addresses.
        Pattern("ip", "IP", re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
        )),

        # 9. Hostnames / FQDNs (multi-label). Filenames rejected via validate.
        Pattern("hostname", "HOST", re.compile(
            r"\b(?:[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,24}\b"
        ), validate=_hostname_ok),

        # 10. Phone numbers (conservative; runs last).
        Pattern("phone", "PHONE", re.compile(
            r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]?\d{4}(?!\w)"
        )),
    ]


# Map config category names -> the categories a pattern covers. ``ipv6`` and
# ``ip`` both fall under the config key ``ip``/``ipv6``; keep both selectable.
CATEGORY_ALIASES: dict[str, set[str]] = {
    "ip": {"ip"},
    "ipv6": {"ipv6"},
    "email": {"email"},
    "hostname": {"hostname"},
    "credential": {"credential"},
    "api_key": {"api_key"},
    "path": {"path"},
    "mac": {"mac"},
    "hash": {"hash"},
    "phone": {"phone"},
}
