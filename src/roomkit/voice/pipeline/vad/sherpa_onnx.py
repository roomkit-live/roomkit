"""Compatibility imports for the sherpa onnx vad stage."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.pipeline.vad.sherpa_onnx import (
        SherpaOnnxVADConfig,
        SherpaOnnxVADProvider,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.pipeline",
        "roomkit_providers.pipeline.vad",
        "roomkit_providers.pipeline.vad.sherpa_onnx",
    }:
        raise
    raise ImportError(
        "This stage requires roomkit-providers>=0.14.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.14.0'."
    ) from exc

__all__ = ["SherpaOnnxVADConfig", "SherpaOnnxVADProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "SherpaOnnxVADConfig": "roomkit_providers.pipeline.vad.SherpaOnnxVADConfig",
        "SherpaOnnxVADProvider": "roomkit_providers.pipeline.vad.SherpaOnnxVADProvider",
    },
)
