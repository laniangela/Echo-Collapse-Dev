from __future__ import annotations

import os


def is_production_env() -> bool:
    value = str(os.getenv("EC_ENV", "") or "").strip().lower()
    return value in {"prod", "production"}


def require_gateway_security_for_production() -> None:
    if not is_production_env():
        return
    token = str(os.getenv("EC_GATEWAY_TOKEN", "") or "").strip()
    if not token:
        raise RuntimeError(
            "EC_GATEWAY_TOKEN must be set when EC_ENV=production to avoid exposing an open gateway."
        )


def fastapi_public_surface_kwargs() -> dict[str, str | None]:
    if not is_production_env():
        return {}
    return {
        "docs_url": None,
        "redoc_url": None,
        "openapi_url": None,
    }
