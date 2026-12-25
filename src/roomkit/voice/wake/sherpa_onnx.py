"""Compatibility imports for Sherpa-ONNX wake phrases."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.pipeline.wake.sherpa_onnx import (
        SherpaOnnxWakeWordConfig,
        SherpaOnnxWakeWordDetector,
    )
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.pipeline",
        "roomkit_providers.pipeline.wake",
        "roomkit_providers.pipeline.wake.sherpa_onnx",
    }:
        raise
    raise ImportError(
        "This stage requires roomkit-providers[sherpa-pipeline]>=0.15.0. "
        "Run python -m pip install --upgrade 'roomkit-providers[sherpa-pipeline]>=0.15.0'."
    ) from exc

__all__ = ["SherpaOnnxWakeWordConfig", "SherpaOnnxWakeWordDetector"]

_deprecate_provider_exports(
    globals(),
    {
        "SherpaOnnxWakeWordConfig": "roomkit_providers.pipeline.wake.SherpaOnnxWakeWordConfig",
        "SherpaOnnxWakeWordDetector": "roomkit_providers.pipeline.wake.SherpaOnnxWakeWordDetector",
    },
)
