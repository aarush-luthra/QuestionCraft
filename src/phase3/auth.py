"""
src/phase3/auth.py
==================
Sign-in and role checks for the governance actions (promote, rollback, train, paper review).

* Users live in ``configs/phase3_users.yaml`` with PBKDF2-SHA256 password hashes (never
  plain text). ``python scripts/manage_users.py`` creates users or resets passwords.
* A successful sign-in returns an HMAC-signed session token (username, role, expiry) in an
  HttpOnly cookie. The signing key comes from ``QC_AUTH_SECRET`` or a random key generated
  once into the Phase 3 state folder (gitignored).
* Roles follow the RACI in governance.py: the course coordinator (or HoD) promotes, rolls
  back and approves papers; the ML engineer trains; anyone signed in can draft a paper.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any

import yaml

from src.phase3.corpus import ROOT, state_dir

USERS_FILE = ROOT / "configs" / "phase3_users.yaml"
COOKIE = "qc_session"
SESSION_SECONDS = 8 * 3600
PBKDF2_ROUNDS = 200_000

ROLE_LABELS = {
    "course-coordinator": "Course coordinator",
    "hod": "Head of department",
    "ml-engineer": "ML engineer",
    "question-setter": "Question setter",
}

# Who may do what (mirrors the RACI table).
PERMISSIONS: dict[str, set[str]] = {
    "model.promote": {"course-coordinator", "hod"},
    "model.rollback": {"course-coordinator", "hod"},
    "model.train": {"ml-engineer"},
    "paper.review": {"course-coordinator", "hod"},
    "paper.generate": {"question-setter", "course-coordinator", "hod", "ml-engineer"},
}


class AuthError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


# ── Passwords ─────────────────────────────────────────────────────────────────


def hash_password(password: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), PBKDF2_ROUNDS)
    return f"pbkdf2_sha256${PBKDF2_ROUNDS}${salt}${digest.hex()}"


def check_password(password: str, stored: str) -> bool:
    try:
        algo, rounds, salt, digest = stored.split("$")
    except ValueError:
        return False
    if algo != "pbkdf2_sha256":
        return False
    calc = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(rounds))
    return hmac.compare_digest(calc.hex(), digest)


def users_file() -> Path:
    return Path(os.getenv("QC_PHASE3_USERS_FILE", USERS_FILE))


def load_users() -> dict[str, dict[str, Any]]:
    """Users from ``QC_PHASE3_USERS`` (hashed YAML, e.g. a deployment secret) or the users file."""
    env = os.getenv("QC_PHASE3_USERS")
    if env:
        return (yaml.safe_load(env) or {}).get("users", {}) or {}
    p = users_file()
    if not p.exists():
        return {}
    return (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("users", {}) or {}


def save_users(users: dict[str, dict[str, Any]]) -> None:
    header = (
        "# QuestionCraft Phase 3 users. Passwords are PBKDF2-SHA256 hashes, never plain text.\n"
        "# Manage with: python scripts/manage_users.py --help\n"
    )
    users_file().write_text(
        header + yaml.safe_dump({"users": users}, sort_keys=True), encoding="utf-8"
    )


def authenticate(username: str, password: str) -> dict[str, str]:
    user = load_users().get(username)
    # Always run a hash so a wrong username costs the same time as a wrong password.
    stored = user["password_hash"] if user else hash_password("x", "00" * 16)
    if not check_password(password, stored) or not user:
        raise AuthError(401, "Wrong username or password.")
    return {"username": username, "role": user["role"], "name": user.get("name", username)}


# ── Session tokens ────────────────────────────────────────────────────────────


def _secret() -> bytes:
    env = os.getenv("QC_AUTH_SECRET")
    if env:
        return env.encode()
    p = state_dir() / ".auth_secret"
    if not p.exists():
        p.write_text(secrets.token_hex(32), encoding="utf-8")
    return p.read_text(encoding="utf-8").strip().encode()


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def issue_token(user: dict[str, str]) -> str:
    payload = _b64(json.dumps({**user, "exp": int(time.time()) + SESSION_SECONDS}).encode())
    sig = _b64(hmac.new(_secret(), payload.encode(), hashlib.sha256).digest())
    return f"{payload}.{sig}"


def read_token(token: str | None) -> dict[str, str] | None:
    if not token or "." not in token:
        return None
    payload, sig = token.rsplit(".", 1)
    good = _b64(hmac.new(_secret(), payload.encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, good):
        return None
    data = json.loads(_unb64(payload))
    if data.get("exp", 0) < time.time():
        return None
    # The role is re-read from the users file, so a demoted user loses rights immediately.
    current = load_users().get(data.get("username", ""))
    if not current:
        return None
    return {"username": data["username"], "role": current["role"], "name": current.get("name", "")}


def require(user: dict[str, str] | None, action: str) -> dict[str, str]:
    if user is None:
        raise AuthError(401, "Sign in to do this.")
    allowed = PERMISSIONS[action]
    if user["role"] not in allowed:
        who = " or ".join(sorted(ROLE_LABELS.get(r, r) for r in allowed))
        raise AuthError(
            403,
            f"Only the {who} can do this. You are signed in as {ROLE_LABELS.get(user['role'], user['role'])}.",
        )
    return user
