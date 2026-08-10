"""Supabase-backed authentication and authorization for KernelForge Web."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
import re
import threading
import time

import httpx
from fastapi import HTTPException, Request, status


WEB_MODE = os.environ.get("KF_DEPLOYMENT_MODE", "local").lower() == "web"


@dataclass(frozen=True)
class UserContext:
    id: str
    email: str
    username: str
    is_admin: bool = False
    is_superadmin: bool = False


LOCAL_USER = UserContext(
    id="local", email="local@kernelforge.invalid", username="local",
    is_admin=True, is_superadmin=True,
)
_AUTH_CACHE_TTL_SECONDS = 30.0
_AUTH_CACHE_MAX_ENTRIES = 512
_AUTH_CACHE: dict[str, tuple[float, UserContext]] = {}
_AUTH_CACHE_LOCK = threading.Lock()


def _cached_user(token: str) -> UserContext | None:
    key = hashlib.sha256(token.encode("utf-8")).hexdigest()
    now = time.monotonic()
    with _AUTH_CACHE_LOCK:
        cached = _AUTH_CACHE.get(key)
        if cached and cached[0] > now:
            return cached[1]
        if cached:
            _AUTH_CACHE.pop(key, None)
    return None


def _remember_user(token: str, user: UserContext) -> None:
    key = hashlib.sha256(token.encode("utf-8")).hexdigest()
    expires_at = time.monotonic() + _AUTH_CACHE_TTL_SECONDS
    with _AUTH_CACHE_LOCK:
        if len(_AUTH_CACHE) >= _AUTH_CACHE_MAX_ENTRIES:
            oldest_key = min(_AUTH_CACHE, key=lambda item: _AUTH_CACHE[item][0])
            _AUTH_CACHE.pop(oldest_key, None)
        _AUTH_CACHE[key] = (expires_at, user)


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Server authentication is not configured ({name}).",
        )
    return value


def _admin_emails() -> set[str]:
    return {
        email.strip().lower()
        for email in os.environ.get("KF_ADMIN_EMAILS", "").split(",")
        if email.strip()
    }


def _profile_state(user_id: str, service_key: str, supabase_url: str) -> tuple[str | None, bool, bool, bool]:
    try:
        response = httpx.get(
            f"{supabase_url}/rest/v1/profiles",
            params={
                "id": f"eq.{user_id}",
                "select": "username,is_admin,is_superadmin,suspended_at",
                "limit": "1",
            },
            headers={"apikey": service_key, "Authorization": f"Bearer {service_key}"},
            timeout=6.0,
        )
        response.raise_for_status()
        rows = response.json()
        return (
            str(rows[0].get("username") or "") if rows else None,
            bool(rows and rows[0].get("is_admin")),
            bool(rows and rows[0].get("is_superadmin")),
            bool(rows and rows[0].get("suspended_at")),
        )
    except (httpx.HTTPError, ValueError, TypeError):
        return None, False, False, False


_USERNAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_]{2,29}$")


def normalize_username(value: str) -> str:
    username = value.strip().lower()
    if not _USERNAME_PATTERN.fullmatch(username):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username must be 3–30 characters using letters, numbers, or underscores.",
        )
    return username


def sign_in_with_identifier(identifier: str, password: str) -> dict:
    """Exchange a username/email and password for a Supabase session."""
    supabase_url = _required_env("SUPABASE_URL").rstrip("/")
    publishable_key = _required_env("SUPABASE_ANON_KEY")
    service_key = _required_env("SUPABASE_SERVICE_ROLE_KEY")
    normalized = identifier.strip().lower()
    if not normalized or not password:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Enter your username or email and password.")

    email = normalized
    if "@" not in normalized:
        username = normalize_username(normalized)
        try:
            lookup = httpx.get(
                f"{supabase_url}/rest/v1/profiles",
                params={"username": f"eq.{username}", "select": "email", "limit": "1"},
                headers={"apikey": service_key, "Authorization": f"Bearer {service_key}"},
                timeout=6.0,
            )
            lookup.raise_for_status()
            rows = lookup.json()
        except (httpx.HTTPError, ValueError, TypeError) as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Authentication provider is temporarily unavailable.",
            ) from error
        if not rows or not rows[0].get("email"):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username/email or password.")
        email = str(rows[0]["email"]).lower()

    try:
        response = httpx.post(
            f"{supabase_url}/auth/v1/token",
            params={"grant_type": "password"},
            json={"email": email, "password": password},
            headers={"apikey": publishable_key, "Content-Type": "application/json"},
            timeout=10.0,
        )
    except httpx.HTTPError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication provider is temporarily unavailable.",
        ) from error
    if response.status_code != 200:
        payload = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
        provider_message = str(payload.get("error_description") or payload.get("msg") or "").lower()
        if "confirm" in provider_message and "email" in provider_message:
            detail = "Confirm your email address before signing in."
        else:
            detail = "Invalid username/email or password."
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=detail)
    payload = response.json()
    return {
        "access_token": payload["access_token"],
        "refresh_token": payload["refresh_token"],
        "expires_in": payload.get("expires_in"),
        "token_type": payload.get("token_type", "bearer"),
    }


def require_user(request: Request) -> UserContext:
    """Validate a Supabase access token, or return the local owner in desktop mode."""
    if not WEB_MODE:
        return LOCAL_USER

    authorization = request.headers.get("authorization", "")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Sign in to continue.")

    token = token.strip()
    cached = _cached_user(token)
    if cached is not None:
        return cached

    supabase_url = _required_env("SUPABASE_URL").rstrip("/")
    publishable_key = _required_env("SUPABASE_ANON_KEY")
    service_key = _required_env("SUPABASE_SERVICE_ROLE_KEY")
    try:
        response = httpx.get(
            f"{supabase_url}/auth/v1/user",
            headers={"apikey": publishable_key, "Authorization": f"Bearer {token}"},
            timeout=6.0,
        )
    except httpx.HTTPError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication provider is temporarily unavailable.",
        ) from error
    if response.status_code != 200:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Your session has expired.")

    payload = response.json()
    user_id = str(payload.get("id") or "")
    email = str(payload.get("email") or "").lower()
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid user session.")
    if not (payload.get("email_confirmed_at") or payload.get("confirmed_at")):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Verify your email address before continuing.")
    username, profile_admin, profile_superadmin, suspended = _profile_state(user_id, service_key, supabase_url)
    if suspended:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="This account is suspended.")
    is_admin = email in _admin_emails() or profile_admin
    user = UserContext(
        id=user_id,
        email=email,
        username=username or email.partition("@")[0],
        is_admin=is_admin,
        is_superadmin=profile_superadmin,
    )
    _remember_user(token, user)
    return user


def require_admin(request: Request) -> UserContext:
    user = require_user(request)
    if not WEB_MODE:
        return user
    supabase_url = _required_env("SUPABASE_URL").rstrip("/")
    service_key = _required_env("SUPABASE_SERVICE_ROLE_KEY")
    username, profile_admin, profile_superadmin, suspended = _profile_state(user.id, service_key, supabase_url)
    is_admin = user.email in _admin_emails() or profile_admin
    if suspended or not is_admin:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Administrator access required.")
    return UserContext(
        id=user.id,
        email=user.email,
        username=username or user.username,
        is_admin=True,
        is_superadmin=profile_superadmin,
    )


def require_superadmin(request: Request) -> UserContext:
    user = require_admin(request)
    if not user.is_superadmin:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Superadmin access required.")
    return user


__all__ = [
    "LOCAL_USER", "UserContext", "WEB_MODE", "normalize_username",
    "require_admin", "require_superadmin", "require_user", "sign_in_with_identifier",
]
