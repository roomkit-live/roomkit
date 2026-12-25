"""Compatibility import for the local audio provider."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.local_audio import LocalAudioBackend
except ImportError as exc:
    if exc.name not in {"roomkit_providers", "roomkit_providers.local_audio"}:
        raise
    raise ImportError(
        "LocalAudioBackend requires roomkit-providers[local-audio]>=0.16.0. "
        "Run python -m pip install --upgrade 'roomkit-providers[local-audio]>=0.16.0'."
    ) from exc

__all__ = ["LocalAudioBackend"]

_deprecate_provider_exports(
    globals(), {"LocalAudioBackend": "roomkit_providers.local_audio.LocalAudioBackend"}
)
