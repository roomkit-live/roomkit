"""AEC (Acoustic Echo Cancellation) providers."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.voice.pipeline.aec.base import AECProvider
from roomkit.voice.pipeline.aec.mock import MockAECProvider

if TYPE_CHECKING:
    from roomkit.voice.pipeline.aec.speex import SpeexAECProvider
    from roomkit.voice.pipeline.aec.webrtc import WebRTCAECProvider
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "SpeexAECProvider": "roomkit.voice.pipeline.aec.speex",
            "WebRTCAECProvider": "roomkit.voice.pipeline.aec.webrtc",
        },
    )

__all__ = ["AECProvider", "MockAECProvider", "SpeexAECProvider", "WebRTCAECProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "SpeexAECProvider": "roomkit_providers.pipeline.aec.SpeexAECProvider",
        "WebRTCAECProvider": "roomkit_providers.pipeline.aec.WebRTCAECProvider",
    },
)
