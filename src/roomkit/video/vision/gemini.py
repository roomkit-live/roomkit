"""Compatibility entry point for Gemini frame analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from roomkit.video.vision._native import NativeVision
from roomkit.video.vision.base import DEFAULT_VISION_PROMPT


@dataclass
class GeminiVisionConfig:
    """Configuration for GeminiVisionProvider.

    Attributes:
        api_key: Google AI API key.
        model: Gemini model name.
        prompt: System prompt for frame analysis.
        max_tokens: Max response tokens.
        temperature: Sampling temperature.
        extra_config: Extra ``GenerateContentConfig`` fields.
        timeout: HTTP timeout in seconds, the read budget of one frame analysis.
        connect_timeout: TCP connect timeout in seconds, apart from ``timeout``.
    """

    api_key: str = field(default="", repr=False)
    model: str = "gemini-3.8-flash"
    prompt: str = DEFAULT_VISION_PROMPT
    max_tokens: int = 1024
    temperature: float = 0.3
    extra_config: dict[str, Any] = field(default_factory=dict)
    timeout: float = 30.0
    connect_timeout: float = 5.0


class GeminiVisionProvider(NativeVision):
    """Analyze selected frames via ``roomkit_providers.vision.gemini.GeminiVision``."""

    _vendor = "gemini"
    _name = "GeminiVision"

    def __init__(self, config: GeminiVisionConfig | None = None) -> None:
        self._config = config or GeminiVisionConfig()
