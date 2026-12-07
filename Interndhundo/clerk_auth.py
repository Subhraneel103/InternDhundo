"""Clerk authentication helpers: JWKS verification and Django User sync."""

from __future__ import annotations

import base64
import logging
import os
import threading
from typing import Any

import jwt
import requests
from django.conf import settings
from django.contrib.auth.models import User

logger = logging.getLogger(__name__)

_jwk_clients: dict[str, jwt.PyJWKClient] = {}
_jwk_lock = threading.Lock()


def get_clerk_frontend_api(publishable_key: str | None = None) -> str:
    """Derive the Clerk Frontend API base URL (e.g. https://xxx.clerk.accounts.dev)."""
    pk = (publishable_key or getattr(settings, "CLERK_PUBLISHABLE_KEY", "") or "").strip()
    if not pk or "_" not in pk:
        return ""
    try:
        encoded = pk.split("_", 2)[2]
        padded = encoded + "=" * (-len(encoded) % 4)
        domain = base64.b64decode(padded).decode("utf-8").rstrip("$").strip()
        if not domain:
            return ""
        return domain if domain.startswith("http") else f"https://{domain}"
    except Exception:
        return ""


def _get_jwk_client(jwks_url: str) -> jwt.PyJWKClient:
    with _jwk_lock:
        client = _jwk_clients.get(jwks_url)
        if client is None:
            client = jwt.PyJWKClient(jwks_url, cache_keys=True)
            _jwk_clients[jwks_url] = client
        return client


def verify_clerk_token(token: str) -> dict[str, Any]:
    """Verify a Clerk session JWT using the instance's JWKS endpoint."""
    if not token:
        raise ValueError("Missing Clerk session token.")

    issuer = (os.environ.get("CLERK_ISSUER") or get_clerk_frontend_api()).rstrip("/")
    jwks_url = (
        os.environ.get("CLERK_JWKS_URL")
        or (f"{issuer}/.well-known/jwks.json" if issuer else "")
    ).strip()

    if not jwks_url:
        raise RuntimeError(
            "Clerk is not configured (set CLERK_PUBLISHABLE_KEY or CLERK_JWKS_URL)."
        )

    jwk_client = _get_jwk_client(jwks_url)
    signing_key = jwk_client.get_signing_key_from_jwt(token)

    decode_kwargs: dict[str, Any] = {
        "algorithms": ["RS256"],
        "leeway": 10,
        "options": {"verify_aud": False},
    }
    if issuer:
        decode_kwargs["issuer"] = issuer

    return jwt.decode(token, signing_key.key, **decode_kwargs)


def _fetch_clerk_user_profile(clerk_user_id: str) -> dict[str, str]:
    secret_key = (getattr(settings, "CLERK_SECRET_KEY", "") or "").strip()
    if not secret_key:
        return {}
    try:
        resp = requests.get(
            f"https://api.clerk.com/v1/users/{clerk_user_id}",
            headers={"Authorization": f"Bearer {secret_key}"},
            timeout=5,
        )
        if not resp.ok:
            return {}
        data = resp.json()
        primary_email_id = data.get("primary_email_address_id")
        email = ""
        for item in data.get("email_addresses") or []:
            if item.get("id") == primary_email_id or not email:
                email = item.get("email_address") or ""
        return {
            "email": email.strip().lower(),
            "username": (data.get("username") or "").strip(),
            "first_name": (data.get("first_name") or "").strip(),
            "last_name": (data.get("last_name") or "").strip(),
        }
    except Exception:
        logger.exception("Failed to fetch Clerk user profile for %s", clerk_user_id)
        return {}


def sync_django_user(claims: dict[str, Any]) -> User:
    """Find or create a Django User corresponding to the verified Clerk subject."""
    clerk_sub = (claims.get("sub") or "").strip()
    if not clerk_sub:
        raise ValueError("Clerk token missing 'sub' claim.")

    profile = _fetch_clerk_user_profile(clerk_sub)
    email = (profile.get("email") or claims.get("email") or "").strip().lower()
    first_name = profile.get("first_name") or (claims.get("first_name") or "")
    last_name = profile.get("last_name") or (claims.get("last_name") or "")

    user = User.objects.filter(username=clerk_sub).first()
    if user is None and email:
        user = User.objects.filter(email__iexact=email).first()

    if user is None:
        user = User.objects.create(
            username=clerk_sub,
            email=email,
            first_name=first_name[:150],
            last_name=last_name[:150],
        )
        user.set_unusable_password()
        user.save(update_fields=["password"])
    else:
        updated_fields: list[str] = []
        if email and user.email != email:
            user.email = email
            updated_fields.append("email")
        if first_name and user.first_name != first_name[:150]:
            user.first_name = first_name[:150]
            updated_fields.append("first_name")
        if last_name and user.last_name != last_name[:150]:
            user.last_name = last_name[:150]
            updated_fields.append("last_name")
        if updated_fields:
            user.save(update_fields=updated_fields)

    return user
