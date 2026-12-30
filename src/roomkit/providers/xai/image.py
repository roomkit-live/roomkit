"""Compatibility entry point for XAI images (RFC §25)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.image._native import NativeImage
from roomkit.providers.xai import image_models as _catalogue
from roomkit.providers.xai.config import XAIImageConfig

if TYPE_CHECKING:
    import httpx2


class XAIImageProvider(NativeImage):
    """Generate images with the native ``roomkit_providers.image.xai.XAIImage`` client."""

    def __init__(
        self, config: XAIImageConfig, *, transport: httpx2.AsyncBaseTransport | None = None
    ) -> None:
        self._bind(config, XAIImageConfig, "xai", "XAIImage", transport)

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Return the offline catalog. User-named deployments have no fixed catalog."""
        return _catalogue.MODELS
