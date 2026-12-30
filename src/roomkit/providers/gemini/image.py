"""Compatibility entry point for Gemini images (RFC §25)."""

from __future__ import annotations

from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.gemini import image_models as _catalogue
from roomkit.providers.gemini.config import GeminiImageConfig
from roomkit.providers.gemini.image_geometry import ASPECT_RATIOS, TIERS, size_geometry
from roomkit.providers.image._native import NativeImage


class GeminiImageProvider(NativeImage):
    """Generate images with the native ``roomkit_providers.image.gemini.GeminiImage`` client."""

    def __init__(self, config: GeminiImageConfig) -> None:
        self._bind(config, GeminiImageConfig, "gemini", "GeminiImage")

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Return the offline catalog. User-named deployments have no fixed catalog."""
        return _catalogue.MODELS

    @staticmethod
    def resolve_size(size: str) -> tuple[str, str]:
        """Translate ``"WIDTHxHEIGHT"`` into Gemini's aspect ratio and size tier.

        Gemini expresses geometry as a named ratio and a resolution tier, not
        as pixels. Translating here is what lets a caller pass one size string
        to every provider (RFC §25.2) instead of learning each vendor's form.
        """
        return size_geometry(size, ASPECT_RATIOS, TIERS, "Gemini")
