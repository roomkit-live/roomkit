"""Resolve the former SDK model lists from the optional native package."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Any

from roomkit._provider_migration import deprecate_provider_exports


def provider_module(path: str) -> ModuleType:
    """Give an installation hint without hiding errors inside the package."""
    try:
        return import_module(path)
    except ModuleNotFoundError as exc:
        if not exc.name or not (path == exc.name or path.startswith(exc.name + ".")):
            raise
        raise ModuleNotFoundError(
            "Offline model discovery requires roomkit-providers>=0.31.0. "
            "Install it with pip or enable the corresponding RoomKit extra.",
            name=exc.name,
        ) from exc


def expose_models(namespace: dict[str, Any], client: str) -> None:
    """Keep MODELS lazy even when the SDK imports a provider's configuration."""
    module, _, name = client.rpartition(".")
    previous = namespace.get("__getattr__")

    def resolve(attribute: str) -> object:
        if attribute == "MODELS":
            return getattr(provider_module(module), name).available_models()
        if previous is not None:
            return previous(attribute)
        raise AttributeError(f"module {namespace['__name__']!r} has no attribute {attribute!r}")

    namespace["__getattr__"] = resolve
    deprecate_provider_exports(namespace, {"MODELS": client + ".available_models()"})
