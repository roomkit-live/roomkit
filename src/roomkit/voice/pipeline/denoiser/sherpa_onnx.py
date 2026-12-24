"""Compatibility imports for the sherpa onnx denoiser stage."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.pipeline.denoiser.sherpa_onnx import (
        SherpaOnnxDenoiserConfig,
        SherpaOnnxDenoiserProvider,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.pipeline",
        "roomkit_providers.pipeline.denoiser",
        "roomkit_providers.pipeline.denoiser.sherpa_onnx",
    }:
        raise
    raise ImportError(
        "This stage requires roomkit-providers>=0.14.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.14.0'."
    ) from exc

__all__ = ["SherpaOnnxDenoiserConfig", "SherpaOnnxDenoiserProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "SherpaOnnxDenoiserConfig": "roomkit_providers.pipeline.denoiser.SherpaOnnxDenoiserConfig",
        "SherpaOnnxDenoiserProvider": (
            "roomkit_providers.pipeline.denoiser.SherpaOnnxDenoiserProvider"
        ),
    },
)
