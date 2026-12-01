"""Signed, expiring session tokens (a minimal JWT-like scheme)."""
import base64
import hashlib
import hmac
import json
import time

from codebases.shopkart import config


class InvalidTokenError(Exception):
    pass


def _sign(payload: bytes) -> str:
    digest = hmac.new(config.TOKEN_SECRET.encode(), payload, hashlib.sha256).digest()
    return base64.urlsafe_b64encode(digest).decode().rstrip("=")


def issue_token(user_id: str, roles: list[str], now: float | None = None) -> str:
    now = now if now is not None else time.time()
    body = {"sub": user_id, "roles": roles, "exp": int(now + config.TOKEN_TTL_SECONDS)}
    payload = base64.urlsafe_b64encode(json.dumps(body).encode())
    return f"{payload.decode()}.{_sign(payload)}"


def verify_token(token: str, now: float | None = None) -> dict:
    now = now if now is not None else time.time()
    try:
        payload_b64, signature = token.split(".")
    except ValueError:
        raise InvalidTokenError("Malformed token")

    # compare_digest prevents timing attacks on the signature check.
    if not hmac.compare_digest(_sign(payload_b64.encode()), signature):
        raise InvalidTokenError("Bad signature")

    body = json.loads(base64.urlsafe_b64decode(payload_b64))
    if body["exp"] < now:
        raise InvalidTokenError("Token expired")
    return body


def require_role(token: str, role: str) -> dict:
    claims = verify_token(token)
    if role not in claims["roles"] and "admin" not in claims["roles"]:
        raise InvalidTokenError(f"Missing role: {role}")
    return claims
