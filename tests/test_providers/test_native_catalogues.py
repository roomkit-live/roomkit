"""SDK discovery resolves the provider catalogue on first use."""

import subprocess
import sys
from importlib import import_module

import pytest


@pytest.mark.parametrize(
    "client",
    [
        "Anthropic",
        "Cerebras",
        "DeepSeek",
        "Gemini",
        "Kimi",
        "Meta",
        "MiniMax",
        "Mistral",
        "Ollama",
        "OpenAI",
        "OpenRouter",
        "PolarGrid",
        "Qwen",
        "XAI",
        "GeminiImage",
        "MetaImage",
        "OpenAIImage",
        "OpenRouterImage",
        "XAIImage",
    ],
)
def test_discovery_and_old_names_use_the_native_catalogue(client: str) -> None:
    image = client.endswith("Image")
    kind, api, catalog = ("image", "image", "image_models") if image else ("llm", "ai", "models")
    vendor = client.removesuffix("Image").lower()
    target = import_module(f"roomkit_providers.{kind}.{vendor}")
    expected = getattr(target, client).available_models()
    sdk = import_module(f"roomkit.providers.{vendor}.{api}")
    provider = getattr(sdk, client + ("Provider" if image else "AIProvider"))
    assert provider.available_models() == expected
    provider.available_models().clear()
    old = import_module(f"roomkit.providers.{vendor}.{catalog}")
    with pytest.warns(FutureWarning, match=rf"import {client}.*available_models") as seen:
        assert expected == old.MODELS
    assert len(seen) == 1


def test_base_install_only_needs_the_binding_on_demand() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules["roomkit_providers"] = None
import roomkit
from roomkit.providers.openai.ai import OpenAIAIProvider
from roomkit.providers.openai.image import OpenAIImageProvider
from roomkit.providers.polargrid.ai import PolarGridAIProvider
assert roomkit.RoomKit
for query in (OpenAIAIProvider.available_models, OpenAIImageProvider.available_models,
              PolarGridAIProvider.available_regions, lambda: roomkit.LocalModel):
    try:
        query()
    except ModuleNotFoundError as error:
        assert "roomkit-providers>=0.31.0" in str(error), error
    else:
        raise AssertionError(query)
""",
        ],
        check=True,
        timeout=20,
    )
