"""Azure AI Studio provider — generates responses via Azure's OpenAI-compatible API."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit.providers._native_chat import native_chat
from roomkit.providers._url_refusal import masking_url_refusal
from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.azure.config import AzureAIConfig
from roomkit.providers.openai.ai import OpenAIAIProvider
from roomkit.providers.utils import import_openai, openai_http_client, openai_timeout

if TYPE_CHECKING:
    import httpx2


class AzureAIProvider(OpenAIAIProvider):
    """AI provider using Azure AI Studio's OpenAI-compatible Chat Completions API.

    Subclasses :class:`OpenAIAIProvider` — only client initialisation and provider
    name differ.  All message building, tool handling, response parsing, and
    streaming are inherited.
    """

    _config: AzureAIConfig

    def __init__(
        self, config: AzureAIConfig, *, transport: httpx2.AsyncBaseTransport | None = None
    ) -> None:
        """*transport* carries every request, as for :class:`OpenAIAIProvider`."""
        self._config = config
        self._native_chat = native_chat(self, config, transport=transport)
        if self._native_chat is not None:
            return
        _openai = import_openai("AzureAIProvider", "azure")
        self._api_status_error = _openai.APIStatusError
        self._api_connection_error = _openai.APIConnectionError
        self._client = masking_url_refusal(
            lambda: _openai.AsyncAzureOpenAI(
                api_key=config.api_key.get_secret_value(),
                azure_endpoint=config.azure_endpoint,
                api_version=config.api_version,
                timeout=openai_timeout(_openai, config),
                max_retries=config.max_retries,
                http_client=openai_http_client(_openai, transport),
            )
        )

    @property
    def _provider_name(self) -> str:
        """Provider identifier used in error messages and telemetry."""
        return "azure"

    @property
    def supports_vision(self) -> bool:
        """True: the configured model is a deployment name its operator chose.

        The parent's fallback prefixes, OpenAI's own model names, say nothing
        of it and reported a deployment named ``vision-prod`` as text-only,
        dropping images before they reached the wire. Passed through, a
        text-only deployment answers with an error (RFC §6.7).
        """
        return True

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Azure exposes user-named deployments, not a fixed model catalog.

        Deployment names are chosen per Azure resource, so there is no
        meaningful offline list — use :meth:`list_models` for the live set.
        """
        return []
