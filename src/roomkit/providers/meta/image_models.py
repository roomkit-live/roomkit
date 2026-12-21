"""Offline capabilities of the Muse image models.

The SDK exposes this catalog even without the native package. Keep it in
sync with MetaImage.available_models(). Per-image charges do not fit the
token-based ModelPricing fields.
"""

from __future__ import annotations

from datetime import date

from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.image.base import IMAGE_GEN_CAPABILITY
from roomkit.providers.image.options import ImageCapabilities, ImageModelInfo

_MUSE_IMAGE = ImageCapabilities(
    options=["output_format", "moderation", "thinking_level", "search_types"],
    formats=["png", "jpeg", "webp"],
    thinking_levels=["minimal", "high"],
    search_types=["web_search", "image_search"],
    # Any "WIDTHxHEIGHT" is taken as an aspect ratio; the provider checks the
    # shape itself.
    sizes=["auto"],
    flexible_size=True,
    max_images=10,
    # Meta states no maximum for multi-image composition; six references were
    # verified. This bound only stops an obviously oversized request early.
    max_references=16,
    verified=date(2026, 9, 27),
)

MODELS: list[ModelInfo] = [
    ImageModelInfo(
        id="muse-image-1.0",
        display_name="Muse Image 1.0",
        supports_vision=True,
        capabilities=[IMAGE_GEN_CAPABILITY, "edit"],
        image=_MUSE_IMAGE,
    ),
    ImageModelInfo(
        id="muse-image-2.0",
        display_name="Muse Image 2.0",
        supports_vision=True,
        capabilities=[IMAGE_GEN_CAPABILITY, "edit"],
        image=ImageCapabilities(
            options=["output_format"],
            formats=["png", "jpeg", "webp"],
            sizes=["auto"],
            flexible_size=True,
            max_references=10,
            verified=date(2026, 12, 20),
        ),
    ),
]
