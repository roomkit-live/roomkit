"""The AI and image providers whose HTTP client RoomKit builds on httpx2, each
built as an integrator builds it and its client opened, for the tests that
walk all of them (RMK-2376).

The Gemini classes share the client :func:`build_genai_client` makes: the
chat, image and Vertex providers and the classifier make it when they are
built, the voice, vision and voice-library ones on their first call, which
``_get_client()`` stands in for. llama.cpp opens its client to poll
``llama-server``'s health: started on ``false``, a server that exits at once,
it polls until that exit, and the start fails naming it.

Each entry builds the provider and opens its client; ``close()`` closes it.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from roomkit.classifiers import ClassifierError, GeminiClassifier, LlamaCppClassifier
from roomkit.providers.ai.base import ProviderError
from roomkit.providers.gemini import (
    GeminiAIProvider,
    GeminiConfig,
    GeminiImageConfig,
    GeminiImageProvider,
    GeminiVertexConfig,
    GeminiVertexProvider,
)
from roomkit.providers.llamacpp import LlamaCppAIProvider, LlamaCppConfig
from roomkit.providers.llamacpp import server as llama_server
from roomkit.providers.openrouter import OpenRouterImageConfig, OpenRouterImageProvider
from roomkit.video.vision import GeminiVisionConfig, GeminiVisionProvider
from roomkit.voice.stt import (
    GeminiSTTConfig,
    GeminiSTTProvider,
    GeminiTranscribeConfig,
    GeminiTranscribeProvider,
)
from roomkit.voice.tts import (
    GeminiTTSConfig,
    GeminiTTSProvider,
    GeminiVoiceLibrary,
    GeminiVoiceLibraryConfig,
)

# A model llama-server would fetch from Hugging Face: no file to find first.
LLAMA_MODEL = "org/model-GGUF:Q8_0"


async def _built(provider: Any) -> Any:
    return provider


async def _first_call(provider: Any) -> Any:
    provider._get_client()  # noqa: SLF001
    return provider


async def _started_on_an_exiting_server(provider: Any, failure: type[Exception]) -> Any:
    """*provider* once its start polled ``false`` until it exited."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(llama_server, "_HEALTH_POLL_S", 0.001)
        with pytest.raises(failure, match="llama-server exited with code 1"):
            await provider.start()
    return provider


def llama_config(**fields: Any) -> LlamaCppConfig:
    """A config that starts ``false`` in place of ``llama-server``."""
    return LlamaCppConfig(model=LLAMA_MODEL, binary="false", **fields)


AI_IMAGE_PROVIDERS: dict[str, Callable[[], Awaitable[Any]]] = {
    "openrouter-image": lambda: _built(
        OpenRouterImageProvider(OpenRouterImageConfig(api_key="k", model="m"))
    ),
    "gemini-ai": lambda: _built(GeminiAIProvider(GeminiConfig(api_key="k"))),
    "gemini-image": lambda: _built(GeminiImageProvider(GeminiImageConfig(api_key="k"))),
    # No credentials: the SDK resolves the ADC chain on the first request.
    "gemini-vertex": lambda: _built(
        GeminiVertexProvider(GeminiVertexConfig(project="p", location="us-central1"))
    ),
    "gemini-classifier": lambda: _built(GeminiClassifier("k")),
    "gemini-tts": lambda: _first_call(GeminiTTSProvider(GeminiTTSConfig(api_key="k"))),
    "gemini-voice-library": lambda: _first_call(
        GeminiVoiceLibrary(GeminiVoiceLibraryConfig(api_key="k"))
    ),
    "gemini-stt": lambda: _first_call(GeminiSTTProvider(GeminiSTTConfig(api_key="k"))),
    "gemini-transcribe": lambda: _first_call(
        GeminiTranscribeProvider(GeminiTranscribeConfig(api_key="k"))
    ),
    "gemini-vision": lambda: _first_call(GeminiVisionProvider(GeminiVisionConfig(api_key="k"))),
    "llamacpp": lambda: _started_on_an_exiting_server(
        LlamaCppAIProvider(llama_config()), ProviderError
    ),
    "llamacpp-classifier": lambda: _started_on_an_exiting_server(
        LlamaCppClassifier(llama_config()), ClassifierError
    ),
}
