"""Password hashing and session helpers for multi-user hosted VoiceVault."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from datetime import UTC, datetime, timedelta

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def validate_email(email: str) -> str:
    clean = email.strip().lower()
    if not _EMAIL_RE.match(clean) or len(clean) > 200:
        raise ValueError("Please enter a valid email address.")
    return clean


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"{salt}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt, expected_hex = stored.split("$", 1)
    except ValueError:
        return False
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return hmac.compare_digest(dk.hex(), expected_hex)


def new_session_token() -> str:
    return secrets.token_urlsafe(32)


def hash_session_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def session_expiry_iso(days: int = 30) -> str:
    return (datetime.now(UTC) + timedelta(days=max(1, days))).isoformat()


def is_expired(expires_at_iso: str) -> bool:
    try:
        return datetime.now(UTC) > datetime.fromisoformat(expires_at_iso)
    except ValueError:
        return True
