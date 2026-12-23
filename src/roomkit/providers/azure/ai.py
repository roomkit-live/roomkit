"""AzureAI chat through roomkit-providers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit.providers._native_chat import NativeChatProvider
from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.azure.config import AzureAIConfig
from roomkit.providers.openai.ai import OpenAIAIProvider

if TYPE_CHECKING:
    import httpx2


class AzureAIProvider(OpenAIAIProvider):
    """Use the native AzureAI chat client with the SDK configuration."""

    _vendor = "azure"

    def __init__(
        self, config: AzureAIConfig, *, transport: httpx2.AsyncBaseTransport | None = None
    ) -> None:
        NativeChatProvider.__init__(
            self, config, AzureAIConfig, self._vendor, "AzureAI", transport=transport
        )
        self._official = False

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Azure exposes user-named deployments, not a fixed model catalog.

        Deployment names are chosen per Azure resource, so there is no
        meaningful offline list — use :meth:`list_models` for the live set.
        """
        return []
