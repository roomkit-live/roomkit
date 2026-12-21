"""Compatibility entry point for OpenAI frame analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from roomkit.providers.utils import refuse_httpx_transport
from roomkit.video.vision._native import NativeVision
from roomkit.video.vision.base import DEFAULT_VISION_PROMPT

if TYPE_CHECKING:
    import httpx2


@dataclass
class OpenAIVisionConfig:
    """Configuration for OpenAIVisionProvider.

    Attributes:
        api_key: API key. Use ``"ollama"`` for Ollama (ignored).
        base_url: API base URL. Defaults to OpenAI.
        model: Model name.
        prompt: System prompt for frame analysis.
        max_tokens: Max response tokens.
        temperature: Sampling temperature.
        timeout: HTTP timeout in seconds.
        detail: Image detail level (``low``, ``high``, ``auto``).
        connect_timeout: TCP connect timeout in seconds, apart from ``timeout``.
        supports_response_schema: Whether the server applies a ``json_schema``
            response format (RFC §6.7). OpenAI and Ollama's ``/v1`` do; set
            ``False`` for a server that does not.
    """

    api_key: str = field(default="ollama", repr=False)
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen3.5"
    prompt: str = DEFAULT_VISION_PROMPT
    max_tokens: int = 100
    temperature: float = 0.3
    timeout: float = 30.0
    detail: Literal["low", "high", "auto"] = "low"
    connect_timeout: float = 5.0
    supports_response_schema: bool = True


class OpenAIVisionProvider(NativeVision):
    """Analyze selected frames via ``roomkit_providers.vision.openai.OpenAIVision``."""

    _vendor = "openai"
    _name = "OpenAIVision"

    def __init__(
        self,
        config: OpenAIVisionConfig | None = None,
        *,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        self._config = config or OpenAIVisionConfig()
        refuse_httpx_transport(transport, self._name)
        self._transport = transport
