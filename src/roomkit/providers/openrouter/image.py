"""Compatibility entry point for OpenRouter images (RFC §25)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.image._native import NativeImage
from roomkit.providers.openrouter import image_models as _catalogue
from roomkit.providers.openrouter.config import OpenRouterImageConfig

if TYPE_CHECKING:
    import httpx2


class OpenRouterImageProvider(NativeImage):
    """Generate images with ``roomkit_providers.image.openrouter.OpenRouterImage`` client."""

    def __init__(
        self, config: OpenRouterImageConfig, *, transport: httpx2.AsyncBaseTransport | None = None
    ) -> None:
        self._bind(config, OpenRouterImageConfig, "openrouter", "OpenRouterImage", transport)

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Return the offline catalog. User-named deployments have no fixed catalog."""
        return _catalogue.MODELS
