"""Authentication with JWT, and role and account checks."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from functools import lru_cache
from typing import Annotated, Any

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import Settings, get_settings

ALL_ACCOUNTS = "*"


class Role(StrEnum):
    VIEWER = "viewer"
    AUDITOR = "auditor"
    APPROVER = "approver"


@dataclass(frozen=True)
class Principal:
    subject: str
    roles: frozenset[str]
    accounts: frozenset[str]

    def has(self, role: Role) -> bool:
        """Auditors and approvers can also read. Neither can do the other's job."""
        return role in self.roles or (role == Role.VIEWER and bool(self.roles & set(Role)))

    def can_see(self, account_id: str) -> bool:
        return ALL_ACCOUNTS in self.accounts or account_id in self.accounts


@lru_cache
def _jwks_client(url: str) -> jwt.PyJWKClient:
    return jwt.PyJWKClient(url, cache_keys=True, timeout=5)


def decode_token(token: str, settings: Settings) -> Principal:
    """Raises ``jwt.PyJWTError`` for any token that is not valid."""
    key: Any
    if settings.auth_mode == "jwks":
        key = _jwks_client(settings.jwks_url or "").get_signing_key_from_jwt(token).key
        algorithms = ["RS256", "ES256"]
    else:
        key = settings.jwt_secret.get_secret_value()
        algorithms = ["HS256"]
    claims = jwt.decode(
        token,
        key,
        algorithms=algorithms,
        audience=settings.jwt_audience,
        issuer=settings.jwt_issuer,
        options={"require": ["exp", "sub", "iss", "aud"]},
    )
    return Principal(
        subject=str(claims["sub"]),
        roles=frozenset(_strings(claims.get("roles"))),
        accounts=frozenset(_strings(claims.get("accounts"))),
    )


def _strings(value: Any) -> list[str]:
    return [str(item) for item in value] if isinstance(value, list) else []


def create_token(settings: Settings, subject: str, roles: list[str], accounts: list[str], hours: int) -> str:
    """Issue a token for local use. In production, tokens come from your identity provider."""
    if settings.auth_mode != "hs256":
        raise ValueError("Tokens are issued by the identity provider when AUTH_MODE=jwks")
    now = datetime.now(UTC)
    claims = {
        "sub": subject,
        "roles": roles,
        "accounts": accounts,
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "iat": now,
        "exp": now + timedelta(hours=hours),
    }
    return jwt.encode(claims, settings.jwt_secret.get_secret_value(), algorithm="HS256")


_bearer = HTTPBearer(auto_error=False)


def current_principal(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> Principal:
    unauthorized = HTTPException(
        status.HTTP_401_UNAUTHORIZED, "Invalid or missing token", {"WWW-Authenticate": "Bearer"}
    )
    if credentials is None:
        raise unauthorized
    try:
        return decode_token(credentials.credentials, settings)
    except jwt.PyJWTError as exc:
        raise unauthorized from exc


def require(role: Role) -> Callable[..., Principal]:
    def check(principal: Annotated[Principal, Depends(current_principal)]) -> Principal:
        if not principal.has(role):
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"This needs the {role} role")
        return principal

    return check
