"""The voice providers, the SSE source and the WebSocket avatar whose HTTP
client RoomKit builds on httpx2, each built as an integrator builds it and its
client opened, for the tests that walk all of them (RMK-2376).

The TTS and STT providers build their client on first use, which
``_get_client()`` (``_http_client()`` for STT) stands in for. The others build
one for a call: Rime's ``list_voices()``, the SSE source's ``start()`` for each
connection, the avatar's ``start()`` beside the one it keeps. Those calls go to
a loopback port nothing listens on, so no request leaves the machine: Rime's
listing and the source's start fail on the refused connection, the avatar's
start logs it and starts all the same, then stops.

Each entry builds the object and opens its client; ``close()`` closes it.
"""

from __future__ import annotations

import socket
import sys
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest

from roomkit.sources.sse import SSESource
from roomkit.video.avatar.websocket import WebSocketAvatarProvider
from roomkit.voice.stt.meta import MetaSTTConfig, MetaSTTProvider
from roomkit.voice.stt.voxtral import VoxtralSTTConfig, VoxtralSTTProvider
from roomkit.voice.tts import rime
from roomkit.voice.tts.azure_speech import AzureSpeechTTSConfig, AzureSpeechTTSProvider
from roomkit.voice.tts.fish_audio import FishAudioTTSConfig, FishAudioTTSProvider
from roomkit.voice.tts.fluxions import FluxionsTTSConfig, FluxionsTTSProvider
from roomkit.voice.tts.grok import GrokTTSConfig, GrokTTSProvider
from roomkit.voice.tts.rime import RimeTTSConfig, RimeTTSProvider
from roomkit.voice.tts.voxtral import VoxtralTTSConfig, VoxtralTTSProvider


@contextmanager
def refusing_url() -> Iterator[str]:
    """A loopback URL whose port nothing listens on: a connection to it is
    refused at once.

    Linux refuses a port that is bound and not listening, which keeps any other
    socket off it meanwhile. macOS lets a connection to such a port wait out its
    timeout instead, so there the port is released before use: it is refused as
    long as no other socket takes that ephemeral port during the test."""
    with socket.socket() as bound:
        bound.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{bound.getsockname()[1]}"
        if sys.platform == "linux":
            yield url
            return
    yield url


async def _first_use(provider: Any, opens: str = "_get_client") -> Any:
    getattr(provider, opens)()
    return provider


async def _rime_lists_voices() -> Any:
    provider = RimeTTSProvider(RimeTTSConfig(api_key="k"))
    with refusing_url() as url, pytest.MonkeyPatch.context() as patch:
        patch.setattr(rime, "_VOICES_URL", f"{url}/voices")
        with pytest.raises(httpx2.ConnectError):
            await provider.list_voices()
    return provider


async def _never_emitted(message: Any) -> Any:
    raise AssertionError("the connection is refused before any event")


async def _sse_starts() -> Any:
    with refusing_url() as url:
        source = SSESource(f"{url}/events", channel_id="sse")
        with pytest.raises(httpx2.ConnectError):
            await source.start(_never_emitted)
    return SimpleNamespace(close=source.stop)


async def _avatar_starts() -> Any:
    with refusing_url() as url:
        avatar = WebSocketAvatarProvider(url)
        await avatar.start(b"png")
        assert avatar.is_started
        await avatar.stop()
    return avatar


VOICE_VIDEO_SOURCE_PROVIDERS: dict[str, Callable[[], Awaitable[Any]]] = {
    "fish-audio-tts": lambda: _first_use(FishAudioTTSProvider(FishAudioTTSConfig(api_key="k"))),
    "voxtral-tts": lambda: _first_use(VoxtralTTSProvider(VoxtralTTSConfig(api_key="k"))),
    "fluxions-tts": lambda: _first_use(FluxionsTTSProvider(FluxionsTTSConfig(api_key="k"))),
    "grok-tts": lambda: _first_use(GrokTTSProvider(GrokTTSConfig(api_key="k"))),
    "azure-speech-tts": lambda: _first_use(
        AzureSpeechTTSProvider(AzureSpeechTTSConfig(api_key="k", region="swedencentral"))
    ),
    "rime-tts": _rime_lists_voices,
    "voxtral-stt": lambda: _first_use(
        VoxtralSTTProvider(VoxtralSTTConfig(api_key="k")), "_http_client"
    ),
    "meta-stt": lambda: _first_use(MetaSTTProvider(MetaSTTConfig(api_key="k")), "_http_client"),
    "sse-source": _sse_starts,
    "websocket-avatar": _avatar_starts,
}
