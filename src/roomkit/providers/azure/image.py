"""Azure OpenAI image provider — draws via Azure's images endpoint (RFC §25)."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from roomkit.providers._url_refusal import masking_url_refusal
from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.azure.config import AzureImageConfig
from roomkit.providers.openai.image import OpenAIImageProvider
from roomkit.providers.utils import import_openai, openai_http_client, openai_timeout

if TYPE_CHECKING:
    import httpx2


class AzureImageProvider(OpenAIImageProvider):
    """Image provider using the images endpoint of an Azure OpenAI resource.

    Subclasses :class:`OpenAIImageProvider` the way the chat providers pair up
    — Azure serves the same ``gpt-image-*`` lineup through the same SDK, so
    request building, the generate/edit split, response mapping and usage
    accounting are all inherited. Two things are genuinely Azure's: the
    client (endpoint, key and API version instead of a bearer token), and the
    catalog (none — deployments are user-named).
    """

    _config: AzureImageConfig

    def __init__(
        self, config: AzureImageConfig, *, transport: httpx2.AsyncBaseTransport | None = None
    ) -> None:
        """*transport* carries every request, as for :class:`OpenAIImageProvider`."""
        _openai = import_openai("AzureImageProvider", "azure")
        self._config = config
        # The client openai 3.x runs on, installed with it: its errors are read.
        self._httpx2 = import_module("httpx2")
        self._api_status_error = _openai.APIStatusError
        self._api_connection_error = _openai.APIConnectionError
        self._client = masking_url_refusal(
            lambda: _openai.AsyncAzureOpenAI(
                api_key=config.api_key.get_secret_value(),
                azure_endpoint=config.azure_endpoint,
                api_version=config.api_version,
                timeout=openai_timeout(_openai, config),
                # No SDK retry: a paid generation is never retried automatically
                # (RFC §25.2).
                max_retries=0,
                http_client=openai_http_client(_openai, transport),
            )
        )

    @property
    def _provider_name(self) -> str:
        """Provider identifier used in error messages and telemetry."""
        return "azure"

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Azure exposes user-named deployments, not a fixed model catalog.

        The reason :meth:`AzureAIProvider.available_models` gives holds here
        too: deployment names are chosen per Azure resource, so there is no
        meaningful offline list. Rates for the underlying ``gpt-image-*``
        models are Azure's own, not OpenAI's, so the OpenAI image catalog is
        deliberately not inherited either.
        """
        return []
