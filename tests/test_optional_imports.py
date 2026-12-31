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
assert all(type(client).__module__.startswith("roomkit_providers.") for client in clients)
print(len(clients))
"""


def test_openai_clients_build_without_httpx() -> None:
    """The SDK builds native clients even when httpx is unavailable."""
    proc = subprocess.run(
        [sys.executable, "-c", _CLIENTS_ON_THE_OPENAI_SDK],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-1200:]
    assert proc.stdout.strip() == "11"


# The providers' own lists, read as the tests that walk them read them: each
# built as an integrator builds it, and the client it builds on first use
# opened. google-genai builds its sync client on httpx2 as well, unless
# GOOGLE_GENAI_HTTP_CLIENT names httpx.
_PROVIDERS_WITHOUT_HTTPX = """
import asyncio
import os
import secrets
import sys
sys.modules['httpx'] = None
os.environ.pop('GOOGLE_GENAI_HTTP_CLIENT', None)

from tests.ai_image_providers import HTTPX2_AI_IMAGE_PROVIDERS
import httpx2
from tests.messaging_providers import MESSAGING_PROVIDERS
from tests.voice_video_source_providers import VOICE_VIDEO_SOURCE_PROVIDERS
from roomkit_providers.stt.deepgram import DeepgramSTTConfig, DeepgramSTTProvider
from roomkit_providers.stt.gemini import (
    GeminiSTTConfig, GeminiSTTProvider, GeminiTranscribeConfig, GeminiTranscribeProvider,
)
from roomkit_providers.stt.gradium import GradiumSTTConfig, GradiumSTTProvider
from roomkit_providers.stt.azure_mai import AzureMAISTTConfig, AzureMAISTTProvider
from roomkit_providers.stt.rime import RimeSTTConfig, RimeSTTProvider
from roomkit_providers.stt.voxtral import VoxtralSTTConfig, VoxtralSTTProvider
from roomkit_providers.stt.meta import MetaSttConfig, MetaSttProvider
from roomkit_providers.tts.azure_speech import AzureSpeechTTSConfig, AzureSpeechTTSProvider
from roomkit_providers.tts.fish_audio import FishAudioTTSConfig, FishAudioTTSProvider
from roomkit_providers.tts.gemini import GeminiTTSConfig, GeminiTTSProvider
from roomkit_providers.tts.gemini_library import GeminiVoiceLibraryConfig, GeminiVoiceLibrary
from roomkit_providers.tts.fluxions import FluxionsTTSConfig, FluxionsTTSProvider
from roomkit_providers.tts.grok import GrokTTSConfig, GrokTTSProvider
from roomkit_providers.tts.rime import RimeTTSConfig, RimeTTSProvider
from roomkit_providers.tts.voxtral import VoxtralTTSConfig, VoxtralTTSProvider


async def build_and_close_all():
    providers = [
        build(transport=httpx2.MockTransport(lambda _: httpx2.Response(200)))
        for build in MESSAGING_PROVIDERS.values()
    ]
    providers += [await build() for build in HTTPX2_AI_IMAGE_PROVIDERS.values()]
    providers += [await build() for build in VOICE_VIDEO_SOURCE_PROVIDERS.values()]
    # Native speech providers own their transports.
    speech = AzureSpeechTTSConfig(api_key=secrets.token_hex(16), region="westus")
    providers.append(AzureSpeechTTSProvider(speech))
    providers.append(FishAudioTTSProvider(FishAudioTTSConfig(api_key=secrets.token_hex(16))))
    providers.append(GeminiTTSProvider(GeminiTTSConfig(api_key=secrets.token_hex(16))))
    providers.append(GeminiVoiceLibrary(GeminiVoiceLibraryConfig(api_key=secrets.token_hex(16))))
    providers.append(FluxionsTTSProvider(FluxionsTTSConfig(api_key=secrets.token_hex(16))))
    providers.append(GrokTTSProvider(GrokTTSConfig(api_key=secrets.token_hex(16))))
    providers.append(RimeTTSProvider(RimeTTSConfig(api_key=secrets.token_hex(16))))
    providers.append(VoxtralTTSProvider(VoxtralTTSConfig(api_key=secrets.token_hex(16))))
    providers.append(DeepgramSTTProvider(DeepgramSTTConfig(api_key=secrets.token_hex(16))))
    providers.append(GeminiSTTProvider(GeminiSTTConfig(api_key=secrets.token_hex(16))))
    live = GeminiTranscribeConfig(api_key=secrets.token_hex(16))
    providers.append(GeminiTranscribeProvider(live))
    providers.append(GradiumSTTProvider(GradiumSTTConfig(api_key=secrets.token_hex(16))))
    azure = AzureMAISTTConfig(
        endpoint="https://resource.services.ai.azure.com", api_key=secrets.token_hex(16)
    )
    providers.append(AzureMAISTTProvider(azure))
    providers.append(RimeSTTProvider(RimeSTTConfig(api_key=secrets.token_hex(16))))
    providers.append(VoxtralSTTProvider(VoxtralSTTConfig(api_key=secrets.token_hex(16))))
    providers.append(MetaSttProvider(MetaSttConfig(api_key=secrets.token_hex(16))))
    for provider in providers:
        await provider.close()
    return len(providers)


print(asyncio.run(build_and_close_all()))
"""


def test_httpx2_and_native_clients_build_without_httpx() -> None:
    """Construct and close the httpx2 clients and native speech without httpx."""
    proc = subprocess.run(
        [sys.executable, "-c", _PROVIDERS_WITHOUT_HTTPX],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd=Path(__file__).parents[1],
    )
    assert proc.returncode == 0, proc.stderr[-1200:]
    assert proc.stdout.strip() == "25"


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


def test_public_helpers_and_teams_contract_without_providers() -> None:
    code = """
import sys
sys.modules["roomkit_providers"] = None
sys.modules["roomkit_tools"] = None
from roomkit.tasks import deliver_task_result
from roomkit.telemetry import log_content, redact
from roomkit.tools import quoted
from roomkit.video.vision import frame_to_jpeg
from roomkit.providers.teams import MockTeamsProvider, TeamsProvider

assert issubclass(MockTeamsProvider, TeamsProvider)
assert all(map(callable, (deliver_task_result, log_content, redact, frame_to_jpeg)))
assert quoted("demo", 20) == "“demo”"
try:
    from roomkit.providers.teams import TeamsMember
except ImportError as exc:
    assert "roomkit-providers>=0.33.0" in str(exc)
else:
    raise AssertionError("TeamsMember must come from the optional provider")
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
