"""Exercise Azure images through the SDK and native transport."""

from __future__ import annotations

import base64
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx2
import pytest

from roomkit.providers.ai.base import ProviderError
from roomkit.providers.azure.config import AzureImageConfig

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    "YPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)
PNG_B64 = base64.b64encode(PNG).decode("ascii")


def _provider(**overrides: Any) -> Any:
    from roomkit.providers.azure.image import AzureImageProvider
    from tests.test_providers.image_wire import connected

    defaults: dict[str, Any] = {
        "api_key": "placeholder",
        "azure_endpoint": "https://paint.openai.azure.com",
        "model": "img-deploy",
    }
    defaults.update(overrides)
    return connected(AzureImageProvider, AzureImageConfig(**defaults))


def _response(count: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        data=[SimpleNamespace(b64_json=PNG_B64, revised_prompt=None) for _ in range(count)],
        output_format="png",
        usage=None,
    )


async def test_deployment_version_and_key() -> None:
    provider = _provider(api_version="2025-04-01-preview")
    provider.wire.reply = _response()
    await provider.generate("one")
    [request] = provider.wire.requests
    assert request.headers["api-key"] == "placeholder"
    assert "authorization" not in request.headers
    assert request.url.path == "/openai/deployments/img-deploy/images/generations"
    assert request.url.params["api-version"] == "2025-04-01-preview"
    assert provider.model_name == "img-deploy"


async def test_generate_addresses_the_deployment() -> None:
    provider = _provider()
    provider.wire.reply = _response()

    [result] = await provider.generate("an origami fox")

    assert result.decoded() == PNG
    kwargs = provider.wire.body
    assert kwargs["model"] == "img-deploy"


async def test_sizes_pass_through_normalized() -> None:
    """A deployment name hides which model's size list applies, so Azure judges."""
    provider = _provider()
    provider.wire.reply = _response()

    await provider.generate("a fox", size="2048X1152")

    assert provider.wire.body["size"] == "2048x1152"


async def test_a_malformed_size_is_still_refused_locally() -> None:
    provider = _provider()
    provider.wire.reply = _response()

    with pytest.raises(ValueError, match="WIDTHxHEIGHT"):
        await provider.generate("a fox", size="huge")
    assert not provider.wire.requests


async def test_errors_name_azure_as_the_provider() -> None:
    provider = _provider()
    provider.wire.reply = httpx2.Response(400, json={"error": {"message": "boom"}})

    with pytest.raises(ProviderError) as exc_info:
        await provider.generate("a fox")
    assert exc_info.value.provider == "azure"
    assert exc_info.value.status_code == 400


async def test_a_short_response_reports_azure_in_its_message() -> None:
    provider = _provider()
    provider.wire.reply = _response(count=1)

    with pytest.raises(ProviderError, match="azure returned 1 image"):
        await provider.generate("two foxes", n=2)


def test_the_catalog_is_empty_because_deployments_are_user_named() -> None:
    from roomkit.providers.azure.image import AzureImageProvider

    assert AzureImageProvider.available_models() == []


def test_missing_sdk_names_the_extra() -> None:
    with (
        patch.dict("sys.modules", {"roomkit_providers.image.azure": None}),
        pytest.raises(ImportError, match=r"roomkit\[azure\]"),
    ):
        from roomkit.providers.azure.image import AzureImageProvider

        AzureImageProvider(
            AzureImageConfig(api_key="k", azure_endpoint="https://x", model="img-deploy")
        )
