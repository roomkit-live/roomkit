"""Compatibility imports for the aicoustics denoiser stage."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.pipeline.denoiser.aicoustics import (
        AICousticsDenoiserConfig,
        AICousticsDenoiserProvider,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.pipeline",
        "roomkit_providers.pipeline.denoiser",
        "roomkit_providers.pipeline.denoiser.aicoustics",
    }:
        raise
    raise ImportError(
        "This stage requires roomkit-providers[aicoustics]>=0.17.0. "
        "Run python -m pip install --upgrade 'roomkit-providers[aicoustics]>=0.17.0'."
    ) from exc

__all__ = ["AICousticsDenoiserConfig", "AICousticsDenoiserProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "AICousticsDenoiserConfig": "roomkit_providers.pipeline.denoiser.AICousticsDenoiserConfig",
        "AICousticsDenoiserProvider": (
            "roomkit_providers.pipeline.denoiser.AICousticsDenoiserProvider"
        ),
    },
)
