"""Compatibility entry point for OpenAI images (RFC §25)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.image._native import NativeImage
from roomkit.providers.openai import image_models as _catalogue
from roomkit.providers.openai.config import OpenAIImageConfig

if TYPE_CHECKING:
    import httpx2


class OpenAIImageProvider(NativeImage):
    """Generate images with the native ``roomkit_providers.image.openai.OpenAIImage`` client."""

    def __init__(
        self, config: OpenAIImageConfig, *, transport: httpx2.AsyncBaseTransport | None = None
    ) -> None:
        self._bind(config, OpenAIImageConfig, "openai", "OpenAIImage", transport)

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Return the offline catalog. User-named deployments have no fixed catalog."""
        return _catalogue.MODELS
