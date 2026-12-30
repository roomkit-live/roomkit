"""Load optional native clients without changing implicit request destinations."""

from __future__ import annotations

import os
from importlib import import_module
from typing import Any

from roomkit.providers._url_refusal import validate_environment_proxies
from roomkit.providers.utils import refuse_httpx_transport

_GATEWAYS = {
    "openai": "OPENAI_BASE_URL",
    "anthropic": "ANTHROPIC_BASE_URL",
    "gemini": "GOOGLE_GEMINI_BASE_URL",
    "vertex": "GOOGLE_VERTEX_BASE_URL",
}


def check_destination(vendor: str, config: object) -> None:
    """Reject implicit routing the binding cannot honor before handing it a key."""
    if vendor == "gemini":
        mode = "GOOGLE_GENAI_USE_ENTERPRISE"
        if mode not in os.environ:
            mode = "GOOGLE_GENAI_USE_VERTEXAI"
        if os.getenv(mode, "").lower() in {"true", "1"}:
            raise ValueError(f"{mode} requires an explicit Vertex client")
    gateway = _GATEWAYS.get(vendor)
    if gateway and os.getenv(gateway) and not getattr(config, "base_url", None):
        raise ValueError(
            f"The native client cannot honor {gateway}. Set an explicit endpoint "
            "on a configuration that supports it."
        )


def media_client(kind: str, vendor: str, name: str, config: object, transport: object) -> Any:
    """Require native support for the requested operation, even with an old wheel installed."""
    check_destination(vendor, config)
    if transport is None:
        validate_environment_proxies()
    else:
        refuse_httpx_transport(transport, f"{name}Provider")
    path = f"roomkit_providers.{kind}.{vendor}"
    try:
        constructor = getattr(import_module(path), name)
    except (ModuleNotFoundError, AttributeError) as exc:
        if isinstance(exc, ModuleNotFoundError) and exc.name not in {
            "roomkit_providers",
            f"roomkit_providers.{kind}",
            path,
        }:
            raise
        raise ImportError(
            f"{name} requires roomkit-providers>=0.32.0. Run pip install 'roomkit[{vendor}]'"
        ) from exc
    if transport is None:
        return constructor(config)
    return constructor(config, transport=transport)
