"""Passwords (bcrypt) and login tokens (JWT).

Passwords are never stored: only a bcrypt hash. A token proves who logged in and with which role; it expires.
"""
from __future__ import annotations

import time

import bcrypt
import jwt

ALGORITHM = "HS256"
TOKEN_LIFETIME_S = 8 * 3600


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("ascii")


def check_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("ascii"))
    except ValueError:
        return False


def make_token(secret: str, username: str, role: str, lifetime_s: int = TOKEN_LIFETIME_S) -> str:
    return jwt.encode({"sub": username, "role": role, "exp": int(time.time()) + lifetime_s}, secret, algorithm=ALGORITHM)


def read_token(secret: str, token: str) -> dict | None:
    """The token's data, or None if it is forged, damaged or expired."""
    try:
        return jwt.decode(token, secret, algorithms=[ALGORITHM])
    except jwt.PyJWTError:
        return None
