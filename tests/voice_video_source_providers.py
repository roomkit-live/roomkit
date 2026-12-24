"""The voice providers, the SSE source and the WebSocket avatar whose HTTP
client RoomKit builds on httpx2, each built as an integrator builds it and its
client opened, for the tests that walk all of them (RMK-2376).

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
from roomkit.voice.tts.fish_audio import FishAudioTTSConfig, FishAudioTTSProvider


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
    "sse-source": _sse_starts,
    "websocket-avatar": _avatar_starts,
}
