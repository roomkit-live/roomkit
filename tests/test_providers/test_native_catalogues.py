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
from roomkit.providers.buzz import MockBuzzProvider
from roomkit.providers.sms import MockSMSProvider
from roomkit.providers.teams import MockTeamsProvider
from roomkit.providers.telegram import MockTelegramProvider
from importlib import import_module

assert roomkit.RoomKit
assert all((MockBuzzProvider, MockSMSProvider, MockTeamsProvider, MockTelegramProvider))

# The examples checker makes deprecations fatal when inspecting old SDK
# exports. It needs the replacement path even in a base-only environment.
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("error", FutureWarning)
    try:
        getattr(import_module("roomkit.providers.openai"), "OpenAIAIProvider")
    except FutureWarning as warning:
        assert "from roomkit_providers.llm.openai import OpenAI" in str(warning)
    else:
        raise AssertionError("missing migration warning")

try:
    roomkit.LocalModel
except ModuleNotFoundError as error:
    assert "roomkit-providers>=0.31.0" in str(error), error
else:
    raise AssertionError("expected a missing catalogue")
for module, name in (
    ("openai", "OpenAIConfig"), ("openai", "OpenAIImageConfig"),
    ("polargrid", "PolarGridConfig"), ("telegram", "TelegramBotProvider"),
    ("teams", "BotFrameworkTeamsProvider"), ("buzz", "BuzzAgent"),
    ("sms", "extract_sms_meta"),
):
    try:
        getattr(import_module("roomkit.providers." + module), name)
    except ImportError as error:
        minimum = "0.33.0" if module == "teams" else "0.32.0"
        assert f"roomkit-providers>={minimum}" in str(error), error
    else:
        raise AssertionError(name)

from types import ModuleType
old = ModuleType("roomkit_providers")
old.__version__ = "0.31.1"
sys.modules[old.__name__] = old
try:
    from roomkit.providers.openai import OpenAIConfig
except ImportError as error:
    assert "roomkit-providers>=0.32.0" in str(error) and "0.31.1" in str(error), error
else:
    raise AssertionError("expected an outdated wheel")
""",
        ],
        check=True,
        timeout=20,
    )
