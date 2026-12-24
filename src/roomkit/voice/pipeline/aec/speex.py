"""Compatibility imports for the speex aec stage."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.pipeline.aec.speex import SpeexAECProvider
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.pipeline",
        "roomkit_providers.pipeline.aec",
        "roomkit_providers.pipeline.aec.speex",
    }:
        raise
    raise ImportError(
        "This stage requires roomkit-providers>=0.14.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.14.0'."
    ) from exc

__all__ = ["SpeexAECProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "SpeexAECProvider": "roomkit_providers.pipeline.aec.SpeexAECProvider",
    },
)
