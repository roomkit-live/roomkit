"""Compatibility entry point for Meta images (RFC §25)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.image._native import NativeImage
from roomkit.providers.meta import image_models as _catalogue
from roomkit.providers.meta.config import MetaImageConfig

if TYPE_CHECKING:
    import httpx2


class MetaImageProvider(NativeImage):
    """Generate images with the native ``roomkit_providers.image.meta.MetaImage`` client."""

    def __init__(
        self, config: MetaImageConfig, *, transport: httpx2.AsyncBaseTransport | None = None
    ) -> None:
        self._bind(config, MetaImageConfig, "meta", "MetaImage", transport)

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Return the offline catalog. User-named deployments have no fixed catalog."""
        return _catalogue.MODELS
