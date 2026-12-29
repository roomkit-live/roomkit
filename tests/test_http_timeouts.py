"""Every HTTP client outside ``roomkit.providers`` splits connect from read too.

The providers' own clients are covered by
``tests/test_providers/test_http_timeouts.py``; this file walks the sites the
first pass left out (RMK-149): OpenAI and Gemini vision,
the WebSocket avatar
(three clients), and the SSE source. Each case builds the
object with distinctive values and reads back the ``timeout`` its client
actually received, so the test fails the day one passes the float again.

The native speech transports are covered by loopback tests in roomkit-providers.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any
from unittest.mock import patch

import httpx2
import pytest
from roomkit_providers.sources.sse import SSESource
from roomkit_providers.tts.gemini import GeminiTTSConfig
from roomkit_providers.video import WebSocketAvatarProvider

from roomkit.providers.gemini.config import GeminiConfig, GeminiImageConfig
from roomkit.providers.gemini.image import GeminiImageProvider
from roomkit.providers.gemini.vertex import GeminiVertexConfig
from roomkit.video.vision.gemini import GeminiVisionConfig, GeminiVisionProvider
from roomkit.video.vision.openai import OpenAIVisionConfig, OpenAIVisionProvider
from tests.http_timeout_fakes import RecordingAsyncClient

# Distinctive on purpose: equal values would let a swapped connect/read pass.
TIMEOUT = 42.0
CONNECT = 3.0
_TIMEOUTS: dict[str, float] = {"timeout": TIMEOUT, "connect_timeout": CONNECT}
_AVATAR_URL = "http://avatar.example:8765"
_SSE_URL = "https://stream.example/events"

Builder = Callable[[], Awaitable[Any]]


async def _never_emit(message: Any) -> Any:
    raise AssertionError("the connect is made to fail before any event is read")


# ---------------------------------------------------------------------------
# Builders: one per client construction site outside ``providers/``
# ---------------------------------------------------------------------------


async def _media_timeout(provider_type: Any, config: Any, path: str) -> Any:
    from importlib import import_module
    from unittest.mock import patch

    from roomkit.providers.ai import ProviderError
    from roomkit.providers.image import ImageProvider
    from roomkit.video import VideoFrame

    module, name = path.rsplit(".", 1)
    native = getattr(import_module(module), name)
    seen = []

    def receive(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.extensions["timeout"])
        return httpx2.Response(403, json={"error": {"message": "refused"}})

    def build(config: Any) -> Any:
        return native(config, transport=httpx2.MockTransport(receive))

    with patch(path, side_effect=build):
        provider = provider_type(config)
        try:
            with pytest.raises(ProviderError):
                if isinstance(provider, ImageProvider):
                    await provider.generate("fox")
                else:
                    await provider.analyze_frame(
                        VideoFrame(data=b"frame", codec="h264", width=2, height=2)
                    )
        finally:
            await provider.close()
    [split] = seen
    return httpx2.Timeout(**split)


async def _openai_vision() -> Any:
    return await _media_timeout(
        OpenAIVisionProvider,
        OpenAIVisionConfig(**_TIMEOUTS),
        "roomkit_providers.vision.openai.OpenAIVision",
    )


async def _avatar_start() -> Any:
    """The async client behind ``POST /start``."""
    provider = WebSocketAvatarProvider(_AVATAR_URL, **_TIMEOUTS)
    RecordingAsyncClient.calls.clear()
    with patch("httpx2.AsyncClient", RecordingAsyncClient):
        await provider.start(b"png")
        timeout = RecordingAsyncClient.calls[-1]["timeout"]
        await provider.stop()
    return timeout


async def _avatar_sync() -> Any:
    """The sync client kept for the thread-pool calls (idle frame, restart)."""
    provider = WebSocketAvatarProvider(_AVATAR_URL, **_TIMEOUTS)
    with patch("httpx2.AsyncClient", RecordingAsyncClient):
        await provider.start(b"png")
        assert provider._transport.client is not None
        timeout = provider._transport.client.timeout
        await provider.stop()
    return timeout


async def _avatar_stop() -> Any:
    """The async client behind ``POST /stop``."""
    provider = WebSocketAvatarProvider(_AVATAR_URL, **_TIMEOUTS)
    with patch("httpx2.AsyncClient", RecordingAsyncClient):
        await provider.start(b"png")
        RecordingAsyncClient.calls.clear()
        await provider.stop()
    return RecordingAsyncClient.calls[-1]["timeout"]


class _StreamRefused(RecordingAsyncClient):
    def sse(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("stop here")


async def _sse() -> Any:
    source = SSESource(_SSE_URL, channel_id="sse", **_TIMEOUTS)
    RecordingAsyncClient.calls.clear()
    with (
        patch("httpx2.AsyncClient", _StreamRefused),
        pytest.raises(RuntimeError, match="stop here"),
    ):
        await source.start(_never_emit)
    return RecordingAsyncClient.calls[-1]["timeout"]


async def _gemini_vision() -> Any:
    return await _media_timeout(
        GeminiVisionProvider,
        GeminiVisionConfig(api_key="k", **_TIMEOUTS),
        "roomkit_providers.vision.gemini.GeminiVision",
    )


async def _gemini_image() -> Any:
    return await _media_timeout(
        GeminiImageProvider,
        GeminiImageConfig(api_key="k", **_TIMEOUTS),
        "roomkit_providers.image.gemini.GeminiImage",
    )


CASES: dict[str, tuple[Builder, float | None]] = {
    "openai-vision": (_openai_vision, TIMEOUT),
    "websocket-avatar-start": (_avatar_start, TIMEOUT),
    "websocket-avatar-sync": (_avatar_sync, TIMEOUT),
    "websocket-avatar-stop": (_avatar_stop, TIMEOUT),
    "sse": (_sse, None),
    "gemini-vision": (_gemini_vision, TIMEOUT),
    "gemini-image": (_gemini_image, TIMEOUT),
}


# ---------------------------------------------------------------------------
# The property
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", list(CASES))
async def test_client_timeout_splits_connect_from_read(case: str) -> None:
    build, read = CASES[case]
    timeout = await build()

    # httpx2's, not httpx's: httpx builds with httpx2's Timeout and then fails
    # every request with ``TypeError``, holding the whole Timeout as its
    # connect, which the checks below catch too.
    assert isinstance(timeout, httpx2.Timeout), (
        f"a {type(timeout).__module__} {type(timeout).__name__}"
    )
    assert timeout.connect == CONNECT
    assert timeout.read == read
    assert timeout.write == TIMEOUT
    assert timeout.pool == TIMEOUT


# ---------------------------------------------------------------------------
# The default: the SDKs' own 5 s, on every config and constructor
# ---------------------------------------------------------------------------

# The configs outside providers/; tests/test_providers/test_http_timeouts.py
# holds those of providers/ but Gemini's.
CONFIGS: list[tuple[type[Any], dict[str, Any]]] = [
    (OpenAIVisionConfig, {}),
    (GeminiTTSConfig, {"api_key": "k"}),
    (GeminiVisionConfig, {"api_key": "k"}),
    (GeminiConfig, {"api_key": "k"}),
    (GeminiImageConfig, {"api_key": "k"}),
    (GeminiVertexConfig, {"project": "p", "location": "l"}),
]


@pytest.mark.parametrize(("config_cls", "kwargs"), CONFIGS, ids=[c.__name__ for c, _ in CONFIGS])
def test_connect_timeout_defaults_to_five_seconds(
    config_cls: type[Any], kwargs: dict[str, Any]
) -> None:
    config = config_cls(**kwargs)

    assert config.connect_timeout == 5.0
    assert config.timeout > config.connect_timeout


async def test_constructor_keywords_default_to_five_seconds() -> None:
    avatar = WebSocketAvatarProvider(_AVATAR_URL)
    RecordingAsyncClient.calls.clear()
    with patch("httpx2.AsyncClient", RecordingAsyncClient):
        await avatar.start(b"png")
        try:
            assert RecordingAsyncClient.calls[-1]["timeout"].connect == 5.0
        finally:
            await avatar.stop()
    assert SSESource(_SSE_URL, channel_id="sse")._connect_timeout == 5.0
