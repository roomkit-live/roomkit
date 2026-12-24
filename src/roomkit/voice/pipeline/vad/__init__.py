"""Voice Activity Detection providers."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.voice.pipeline.vad.base import VADConfig, VADEvent, VADEventType, VADProvider
from roomkit.voice.pipeline.vad.denoised import DenoisedVADProvider
from roomkit.voice.pipeline.vad.energy import EnergyVADProvider
from roomkit.voice.pipeline.vad.mock import MockVADProvider

if TYPE_CHECKING:
    from roomkit.voice.pipeline.vad.sherpa_onnx import SherpaOnnxVADConfig, SherpaOnnxVADProvider
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "SherpaOnnxVADConfig": "roomkit.voice.pipeline.vad.sherpa_onnx",
            "SherpaOnnxVADProvider": "roomkit.voice.pipeline.vad.sherpa_onnx",
        },
    )

__all__ = [
    "DenoisedVADProvider",
    "EnergyVADProvider",
    "MockVADProvider",
    "SherpaOnnxVADConfig",
    "SherpaOnnxVADProvider",
    "VADConfig",
    "VADEvent",
    "VADEventType",
    "VADProvider",
]

_deprecate_provider_exports(
    globals(),
    {
        "SherpaOnnxVADConfig": "roomkit_providers.pipeline.vad.SherpaOnnxVADConfig",
        "SherpaOnnxVADProvider": "roomkit_providers.pipeline.vad.SherpaOnnxVADProvider",
    },
)
