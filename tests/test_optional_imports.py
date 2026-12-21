"""``import roomkit`` needs only the base dependencies.

An optional SDK is imported where it is used, never at module level on a path
the package root reaches. The root imports the video vision providers, which
import the Gemini client helper: one ``import httpx`` at the top of that
module broke ``import roomkit`` for every install without the ``httpx`` extra.
The openai SDK 3.x runs on httpx2 and installs no ``httpx`` either, so the
clients RoomKit builds on it must not need one, nor the clients RoomKit builds
on httpx2 itself.
The checks run in a fresh interpreter, because this one has httpx loaded.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_roomkit_imports_without_httpx() -> None:
    code = "import sys; sys.modules['httpx'] = None; import roomkit; print(roomkit.__version__)"
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )
    assert proc.returncode == 0, proc.stderr[-1200:]
    assert proc.stdout.strip(), "the interpreter printed no version"


_CLIENTS_ON_THE_OPENAI_SDK = """
import sys
sys.modules['httpx'] = None

from roomkit.classifiers.openai import OpenAIClassifier
from roomkit.providers.azure.ai import AzureAIProvider
from roomkit.providers.azure.config import AzureAIConfig, AzureImageConfig
from roomkit.providers.azure.image import AzureImageProvider
from roomkit.providers.deepseek import DeepSeekAIProvider, DeepSeekConfig
from roomkit.providers.meta.config import MetaImageConfig
from roomkit.providers.meta.image import MetaImageProvider
from roomkit.providers.openai.ai import OpenAIAIProvider
from roomkit.providers.openai.config import OpenAIConfig, OpenAIImageConfig
from roomkit.providers.openai.image import OpenAIImageProvider
from roomkit.providers.openrouter.ai import OpenRouterAIProvider
from roomkit.providers.openrouter.config import OpenRouterConfig
from roomkit.providers.vllm import VLLMConfig, create_vllm_provider
from roomkit.providers.xai.config import XAIImageConfig
from roomkit.providers.xai.image import XAIImageProvider
from roomkit.video.vision.openai import OpenAIVisionProvider

azure = "https://resource.openai.azure.com"
clients = [
    OpenAIAIProvider(OpenAIConfig(api_key="k", model="m"))._client,
    AzureAIProvider(AzureAIConfig(api_key="k", azure_endpoint=azure, model="m"))._client,
    OpenRouterAIProvider(OpenRouterConfig(api_key="k", model="m"))._client,
    create_vllm_provider(VLLMConfig(model="m"))._client,
    DeepSeekAIProvider(DeepSeekConfig(api_key="k", model="m"))._client,
    OpenAIImageProvider(OpenAIImageConfig(api_key="k", model="m"))._client,
    AzureImageProvider(AzureImageConfig(api_key="k", azure_endpoint=azure, model="m"))._client,
    XAIImageProvider(XAIImageConfig(api_key="k"))._client,
    MetaImageProvider(MetaImageConfig(api_key="k"))._client,
    OpenAIVisionProvider()._get_client(),
    OpenAIClassifier(api_key="k")._client,
]
native, sdk = clients[:5], clients[5:]
assert all(type(client).__module__.startswith("roomkit_providers.llm.") for client in native)
print(len(clients), sorted({type(client.timeout).__name__ for client in sdk}))
"""


def test_the_clients_on_the_openai_sdk_build_without_httpx() -> None:
    """A host that installed ``roomkit[openai]`` alone has httpx2 and no
    httpx: each client RoomKit builds on the SDK is built there, its
    connect/read timeout included (the classifier's is one number)."""
    proc = subprocess.run(
        [sys.executable, "-c", _CLIENTS_ON_THE_OPENAI_SDK],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-1200:]
    assert proc.stdout.strip() == "11 ['Timeout', 'float']"


# The providers' own lists, read as the tests that walk them read them: each
# built as an integrator builds it, and the client it builds on first use
# opened. google-genai builds its sync client on httpx2 as well, unless
# GOOGLE_GENAI_HTTP_CLIENT names httpx.
_PROVIDERS_ON_HTTPX2 = """
import asyncio
import os
import sys
sys.modules['httpx'] = None
os.environ.pop('GOOGLE_GENAI_HTTP_CLIENT', None)

from tests.ai_image_providers import HTTPX2_AI_IMAGE_PROVIDERS
import httpx2
from tests.messaging_providers import MESSAGING_PROVIDERS
from tests.voice_video_source_providers import VOICE_VIDEO_SOURCE_PROVIDERS


async def build_and_close_all():
    providers = [
        build(transport=httpx2.MockTransport(lambda _: httpx2.Response(200)))
        for build in MESSAGING_PROVIDERS.values()
    ]
    providers += [await build() for build in HTTPX2_AI_IMAGE_PROVIDERS.values()]
    providers += [await build() for build in VOICE_VIDEO_SOURCE_PROVIDERS.values()]
    for provider in providers:
        await provider.close()
    return len(providers)


print(asyncio.run(build_and_close_all()))
"""


def test_the_providers_on_httpx2_build_without_httpx() -> None:
    """The messaging, AI, image and voice providers, the SSE source and the
    WebSocket avatar, whose client RoomKit builds on httpx2, a base
    dependency, are built in a host without httpx."""
    proc = subprocess.run(
        [sys.executable, "-c", _PROVIDERS_ON_HTTPX2],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd=Path(__file__).parents[1],
    )
    assert proc.returncode == 0, proc.stderr[-1200:]
    assert proc.stdout.strip() == "21"


def test_sdk_contracts_do_not_load_vendor_configs() -> None:
    code = """
import sys
import roomkit
import roomkit.classifiers
import roomkit.video.vision

vendors = {"cerebras", "openai", "gemini", "llamacpp", "vllm"}
loaded = {name for name in sys.modules if name.startswith("roomkit.providers.")
          and name.split(".")[2] in vendors}
assert not loaded, loaded
from roomkit.providers.cerebras import CerebrasConfig
assert roomkit.CerebrasConfig is CerebrasConfig
from roomkit.classifiers import GeminiClassifier
assert roomkit.GeminiClassifier is GeminiClassifier
from roomkit.video.vision import OpenAIVisionConfig
assert roomkit.video.OpenAIVisionConfig is OpenAIVisionConfig
"""
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )
    assert proc.returncode == 0, proc.stderr[-1200:]


def test_transport_contracts_do_not_require_sdk_provider_configurations() -> None:
    code = """
import importlib
import sys

contracts = {
    "buzz": "BuzzRelayProvider",
    "discord": "DiscordProvider",
    "http": "HTTPProvider",
    "messenger": "MessengerProvider",
    "teams": "TeamsProvider",
    "telegram": "TelegramProvider",
}
for vendor in contracts:
    sys.modules[f"roomkit.providers.{vendor}.config"] = None
for vendor, name in contracts.items():
    package = importlib.import_module(f"roomkit.providers.{vendor}")
    base = importlib.import_module(package.__name__ + ".base")
    assert getattr(package, name) is getattr(base, name)
"""
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )
    assert proc.returncode == 0, proc.stderr[-1200:]
