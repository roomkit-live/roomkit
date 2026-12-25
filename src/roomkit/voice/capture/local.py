"""Compatibility import for the local audio provider."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.local_audio import LocalMicSource
except ImportError as exc:
    if exc.name not in {"roomkit_providers", "roomkit_providers.local_audio"}:
        raise
    raise ImportError(
        "LocalMicSource requires roomkit-providers[local-audio]>=0.16.0. "
        "Run python -m pip install --upgrade 'roomkit-providers[local-audio]>=0.16.0'."
    ) from exc

__all__ = ["LocalMicSource"]

_deprecate_provider_exports(
    globals(), {"LocalMicSource": "roomkit_providers.local_audio.LocalMicSource"}
)
