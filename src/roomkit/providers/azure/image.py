"""Compatibility entry point for Azure images (RFC §25)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.azure.config import AzureImageConfig
from roomkit.providers.openai.image import OpenAIImageProvider

if TYPE_CHECKING:
    import httpx2


class AzureImageProvider(OpenAIImageProvider):
    """Generate images with the native ``roomkit_providers.image.azure.AzureImage`` client."""

    def __init__(
        self, config: AzureImageConfig, *, transport: httpx2.AsyncBaseTransport | None = None
    ) -> None:
        self._bind(config, AzureImageConfig, "azure", "AzureImage", transport)

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Return the offline catalog. User-named deployments have no fixed catalog."""
        return []
