"""User accounts for the control panel, stored in ``<data_dir>/users.json``.

Passwords are kept as salted scrypt hashes. The first run creates ``admin`` with
the password ``password``, flagged so the panel can prompt for a new one.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_USER = "admin"
DEFAULT_PASSWORD = "password"
MIN_PASSWORD = 8
ROLES = ("viewer", "admin")

# Streamlit serves each browser tab from its own thread, and Windows refuses to
# replace a file that another thread has open.
_LOCK = threading.RLock()

_NAME_RE = re.compile(r"[a-z0-9][a-z0-9._-]{1,31}")


class UserError(ValueError):
    """A problem the person using the panel can fix."""


def _hash(password: str, salt: str) -> str:
    return hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2**14, r=8, p=1).hex()


class UserStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        with _LOCK:
            if not self.path.exists():
                self._save({DEFAULT_USER: self._record(DEFAULT_PASSWORD, "admin", default=True)})

    # -- reading ----------------------------------------------------------
    def all(self) -> dict[str, dict]:
        with _LOCK:
            return json.loads(self.path.read_text(encoding="utf-8"))

    def get(self, name: str) -> dict | None:
        return self.all().get(name)

    def verify(self, name: str, password: str) -> str | None:
        """Return the stored username if the password matches."""
        name = name.strip().lower()
        user = self.get(name)
        # Hash even for unknown names, so timing doesn't reveal which exist.
        digest = _hash(password, user["salt"] if user else "00" * 16)
        return name if user and hmac.compare_digest(digest, user["hash"]) else None

    # -- changes ----------------------------------------------------------
    def create(self, name: str, password: str, role: str = "viewer") -> str:
        name = name.strip().lower()
        if not _NAME_RE.fullmatch(name):
            raise UserError("Use 2 to 32 letters, numbers, dots, dashes or underscores for the username.")
        if role not in ROLES:
            raise UserError(f"Unknown role: {role}")
        self._check(password)
        with _LOCK:
            users = self.all()
            if name in users:
                raise UserError(f"There is already a user called {name}.")
            users[name] = self._record(password, role)
            self._save(users)
        return name

    def set_password(self, name: str, password: str) -> None:
        self._check(password)
        with _LOCK:
            users = self.all()
            users[name] = {**self._record(password, users[name]["role"]), "created": users[name]["created"]}
            self._save(users)

    def delete(self, name: str) -> None:
        with _LOCK:
            users = self.all()
            if users[name]["role"] == "admin" and sum(u["role"] == "admin" for u in users.values()) == 1:
                raise UserError("This is the only admin, so it can't be deleted.")
            del users[name]
            self._save(users)

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _check(password: str) -> None:
        if len(password) < MIN_PASSWORD:
            raise UserError(f"Use at least {MIN_PASSWORD} characters for the password.")
        if password == DEFAULT_PASSWORD:
            raise UserError("Choose something other than the default password.")

    @staticmethod
    def _record(password: str, role: str, default: bool = False) -> dict:
        salt = secrets.token_hex(16)
        return {
            "salt": salt, "hash": _hash(password, salt), "role": role,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "default_password": default,
        }

    def _save(self, users: dict[str, dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(users, indent=2), encoding="utf-8")
        tmp.replace(self.path)
