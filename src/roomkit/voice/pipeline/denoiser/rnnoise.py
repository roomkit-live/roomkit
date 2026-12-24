"""Compatibility imports for the rnnoise denoiser stage."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.pipeline.denoiser.rnnoise import RNNoiseDenoiserProvider
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.pipeline",
        "roomkit_providers.pipeline.denoiser",
        "roomkit_providers.pipeline.denoiser.rnnoise",
    }:
        raise
    raise ImportError(
        "This stage requires roomkit-providers>=0.14.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.14.0'."
    ) from exc

__all__ = ["RNNoiseDenoiserProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "RNNoiseDenoiserProvider": "roomkit_providers.pipeline.denoiser.RNNoiseDenoiserProvider",
    },
)
