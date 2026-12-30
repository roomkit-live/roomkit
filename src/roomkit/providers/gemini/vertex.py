"""Gemini chat in a configured Vertex AI project and region."""

from __future__ import annotations

from roomkit._provider_migration import require_vendor_package
from roomkit.providers._native_chat import NativeChatProvider
from roomkit.providers.gemini.ai import GeminiAIProvider

with require_vendor_package():
    from roomkit_providers.llm.vertex import GeminiVertexConfig as GeminiVertexConfig


class GeminiVertexProvider(GeminiAIProvider):
    """Use the native Vertex client with the Gemini model catalog."""

    def __init__(self, config: GeminiVertexConfig) -> None:
        NativeChatProvider.__init__(self, config, GeminiVertexConfig, "vertex", "GeminiVertex")
