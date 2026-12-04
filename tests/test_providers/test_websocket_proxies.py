"""A proxy variable websockets cannot read is refused without its password (RMK-2391).

Opening a WebSocket reads a proxy from the environment (``HTTPS_PROXY``, and
``HTTP_PROXY`` for ``ws://``), and websockets refuses one it cannot read in
words that repeat it whole: ``http://user:s3cret@proxy:8080/x isn't a valid
proxy: path is meaningless``. httpx reads the same URL without complaint, so
an SDK's HTTP client is built under it and its WebSocket is refused.

Each class that opens a WebSocket, itself or through the SDK it is built on,
is built first, then the variable set, then driven through its public API:
the refusal its caller sees, the WebSocket source's health and the logs hold
no password. RMK-2384's tests cover the HTTP clients a build reads it for.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sys
import traceback
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import websockets.asyncio.client
from pydantic import SecretStr
from websockets.exceptions import InvalidProxy

from roomkit.models.delivery import InboundMessage, InboundResult
from roomkit.providers._url_refusal import masking_url_refusal_on_entry
from roomkit.providers.anam import AnamAvatarProvider, AnamConfig, AnamRealtimeProvider
from roomkit.providers.anam import avatar as anam_avatar
from roomkit.providers.anam import realtime as anam_realtime
from roomkit.providers.deepgram import DeepgramAgentConfig, DeepgramAgentProvider
from roomkit.providers.elevenlabs import ElevenLabsRealtimeConfig, ElevenLabsRealtimeProvider
from roomkit.providers.gemini import GeminiLiveProvider
from roomkit.providers.openai import OpenAILiveProvider, OpenAIRealtimeProvider
from roomkit.providers.personaplex import PersonaPlexRealtimeProvider
from roomkit.sources import WebSocketSource
from roomkit.sources.base import SourceStatus
from roomkit.video.avatar import WebSocketAvatarProvider
from roomkit.voice.base import AudioChunk, VoiceSession, VoiceSessionState
from roomkit.voice.realtime import (
    QwenLiveConfig,
    QwenLiveProvider,
    RimeRealtimeConfig,
    RimeRealtimeProvider,
)
from roomkit.voice.stt import (
    AzureMAISTTConfig,
    AzureMAISTTProvider,
    GeminiTranscribeConfig,
    GeminiTranscribeProvider,
    MetaSTTConfig,
    MetaSTTProvider,
    RimeSTTConfig,
    RimeSTTProvider,
    VoxtralSTTConfig,
    VoxtralSTTProvider,
)
from roomkit.voice.tts import (
    ElevenLabsConfig,
    ElevenLabsTTSProvider,
    FishAudioTTSConfig,
    FishAudioTTSProvider,
    GrokTTSConfig,
    GrokTTSProvider,
    RimeTTSConfig,
    RimeTTSProvider,
)
from tests.environment_proxies import set_proxy_environment
from tests.voice_video_source_providers import refusing_url

# A proxy variable websockets cannot read, and its refusal. "s3c" is the
# password's head.
_UNREADABLE_PROXIES: dict[str, tuple[str, str, type[Exception]]] = {
    # A path httpx ignores: the password whole, as written.
    "path": (
        "http://user:s3cret@proxy.example:8080/x",
        "http://proxy.example:8080/x isn't a valid proxy: path is meaningless",
        InvalidProxy,
    ),
    # An unencoded "/" in the password cuts the authority.
    "password-cut": (
        "http://user:s3cr/et@proxy.example:8080",
        "http://proxy.example:8080 isn't a valid proxy: path is meaningless",
        InvalidProxy,
    ),
    # No host: the password reads as the port, which urllib names.
    "no-host": (
        "http://user:s3cret",
        "Port could not be cast to integer value as '***'",
        ValueError,
    ),
    # No host and a "/" in the password: what is left of the URL is refused.
    "no-host-password-cut": (
        "http://user:s3cr/et",
        "http://*** isn't a valid proxy: path is meaningless",
        InvalidProxy,
    ),
    # No host, and a password cut on an unencoded "/", "?" or "#" after a
    # head that reads as a port (digits, or nothing): a port then a path.
    "no-host-port-then-path": (
        "http://user:12/s3cret",
        "http://*** isn't a valid proxy: path is meaningless",
        InvalidProxy,
    ),
    "no-host-empty-port-then-path": (
        "http://user:/s3cret",
        "http://*** isn't a valid proxy: path is meaningless",
        InvalidProxy,
    ),
    "no-host-port-then-query": (
        "http://user:12?s3cret",
        "http://*** isn't a valid proxy: query is meaningless",
        InvalidProxy,
    ),
    "no-user-port-then-path": (
        "http://:12/s3cret",
        "http://*** isn't a valid proxy: hostname isn't provided",
        InvalidProxy,
    ),
    "no-host-port-then-path-and-fragment": (
        "wss://user:12/s3cret#f",
        "wss://*** isn't a valid proxy: scheme wss isn't supported",
        InvalidProxy,
    ),
    # An address with a port and a path cannot be told from those: it is
    # written *** too, the refusal's words kept.
    "address-with-a-path": (
        "http://127.0.0.1:8080/path",
        "http://*** isn't a valid proxy: path is meaningless",
        InvalidProxy,
    ),
    # A port then a lone "/" can only be an address: kept as written.
    "address-with-a-lone-slash": (
        "ftp://proxy.example:8080/",
        "ftp://proxy.example:8080/ isn't a valid proxy: scheme ftp isn't supported",
        InvalidProxy,
    ),
    # The ":" of an IPv6 address in brackets are no port's: kept as written,
    # but with a port.
    "ipv6-address-with-a-path": (
        "http://[::1]/x",
        "http://[::1]/x isn't a valid proxy: path is meaningless",
        InvalidProxy,
    ),
    "ipv6-address-with-a-port-and-a-path": (
        "http://[::1]:8080/x",
        "http://*** isn't a valid proxy: path is meaningless",
        InvalidProxy,
    ),
    # Credentials in brackets, or a password's tail after an unencoded "@"
    # and "[", read as a host, which urllib repeats when no address reads in
    # it (RMK-2484), in either quote repr() picks.
    "bracketed-credentials": (
        "http://[user:s3cret]",
        "'***' does not appear to be an IPv4 or IPv6 address",
        ValueError,
    ),
    "password-with-an-at-and-a-bracket": (
        "http://user:p@[ss:s3cret]",
        "'***' does not appear to be an IPv4 or IPv6 address",
        ValueError,
    ),
    "bracketed-credentials-with-a-quote": (
        "http://[user:s3c'ret]",
        "'***' does not appear to be an IPv4 or IPv6 address",
        ValueError,
    ),
}

_PCM = b"\x00\x01" * 8


def _session() -> VoiceSession:
    return VoiceSession(
        id="s", room_id="r", participant_id="p", channel_id="v", state=VoiceSessionState.CONNECTING
    )


async def _never_emitted(message: InboundMessage) -> InboundResult:
    raise AssertionError("the WebSocket is refused before any message")


async def _texts() -> AsyncIterator[str]:
    yield "Hello."


async def _one_chunk() -> AsyncIterator[AudioChunk]:
    yield AudioChunk(data=_PCM)


async def _drained(stream: AsyncIterator[Any]) -> None:
    async for _ in stream:
        pass


# An opening builds its object, calls ``arm`` (which sets the proxy
# variable), then opens the WebSocket through the public API.
Opening = Callable[[Callable[[], None]], Awaitable[None]]


def _opens(build: Callable[[], Any], use: Callable[[Any], Awaitable[Any]]) -> Opening:
    async def opening(arm: Callable[[], None]) -> None:
        provider = build()
        arm()
        try:
            await use(provider)
        finally:
            await provider.close()

    return opening


async def _personaplex_connects(arm: Callable[[], None]) -> None:
    # Its Opus codec is an optional wheel the test environment leaves out;
    # it is used once the WebSocket is open.
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "sphn", MagicMock())
        await _opens(
            lambda: PersonaPlexRealtimeProvider(server_url="wss://personaplex.example/api/chat"),
            lambda provider: provider.connect(_session()),
        )(arm)


class _AnamSignalling:
    """What ``AnamClient.connect()`` returns: entering it opens the session's
    signalling WebSocket the way the anam SDK does (``anam._signalling``)."""

    async def __aenter__(self) -> Any:
        await websockets.asyncio.client.connect(
            "wss://engine.example/ws?session_id=x", close_timeout=2.0
        )
        raise AssertionError("the WebSocket is refused before it opens")

    async def __aexit__(self, *exc_info: object) -> None:
        return None


def _fake_anam() -> SimpleNamespace:
    """The anam SDK, an optional wheel the test environment leaves out."""
    return SimpleNamespace(
        PersonaConfig=lambda **fields: SimpleNamespace(**fields),
        AnamClient=lambda **fields: SimpleNamespace(connect=_AnamSignalling),
    )


async def _anam_opens(arm: Callable[[], None], provider_module: ModuleType, use: Opening) -> None:
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "anam", _fake_anam())
        patch.setattr(provider_module, "_anam_mod", None)
        await use(arm)


async def _anam_realtime_connects(arm: Callable[[], None]) -> None:
    opening = _opens(
        lambda: AnamRealtimeProvider(AnamConfig(api_key="k", persona_id="p")),
        lambda provider: provider.connect(_session()),
    )
    await _anam_opens(arm, anam_realtime, opening)


async def _anam_avatar_starts(arm: Callable[[], None]) -> None:
    async def opening(arm: Callable[[], None]) -> None:
        avatar = AnamAvatarProvider(AnamConfig(api_key="k", avatar_id="a"))
        arm()
        try:
            await avatar.start(b"png")
        finally:
            await avatar.stop()

    await _anam_opens(arm, anam_avatar, opening)


async def _avatar_feeds(arm: Callable[[], None]) -> None:
    # Started on a port that refuses: the avatar starts all the same.
    with refusing_url() as url:
        avatar = WebSocketAvatarProvider(url)
        await avatar.start(b"png")
        arm()
        try:
            await asyncio.to_thread(avatar.feed_audio, _PCM)
        finally:
            await avatar.stop()


_OPENINGS: dict[str, Opening] = {
    "openai-realtime": _opens(
        lambda: OpenAIRealtimeProvider(api_key="k"),
        lambda provider: provider.connect(_session(), input_sample_rate=24000),
    ),
    "openai-live": _opens(
        lambda: OpenAILiveProvider(api_key="k"), lambda provider: provider.connect(_session())
    ),
    "deepgram-agent": _opens(
        lambda: DeepgramAgentProvider(DeepgramAgentConfig(api_key=SecretStr("k"))),
        lambda provider: provider.connect(_session()),
    ),
    "personaplex": _personaplex_connects,
    "rime-realtime": _opens(
        lambda: RimeRealtimeProvider(RimeRealtimeConfig(api_key="k")),
        lambda provider: provider.connect(_session()),
    ),
    "qwen-live": _opens(
        lambda: QwenLiveProvider(QwenLiveConfig("k")),
        lambda provider: provider.connect(_session()),
    ),
    "gemini-live": _opens(
        lambda: GeminiLiveProvider(api_key="k"), lambda provider: provider.connect(_session())
    ),
    "elevenlabs-realtime": _opens(
        lambda: ElevenLabsRealtimeProvider(ElevenLabsRealtimeConfig(api_key="k", agent_id="a")),
        lambda provider: provider.connect(_session(), output_sample_rate=16000),
    ),
    "elevenlabs-tts-stream": _opens(
        lambda: ElevenLabsTTSProvider(ElevenLabsConfig(api_key="k", stream_input=True)),
        lambda provider: _drained(provider.synthesize_stream_input(_texts())),
    ),
    "fish-audio-tts-stream": _opens(
        lambda: FishAudioTTSProvider(FishAudioTTSConfig(api_key="k")),
        lambda provider: _drained(provider.synthesize_stream_input(_texts())),
    ),
    "grok-tts-stream": _opens(
        lambda: GrokTTSProvider(GrokTTSConfig(api_key="k")),
        lambda provider: _drained(provider.synthesize_stream_input(_texts())),
    ),
    "rime-tts": _opens(
        lambda: RimeTTSProvider(RimeTTSConfig(api_key="k")),
        lambda provider: provider.synthesize("Hello."),
    ),
    "rime-stt": _opens(
        lambda: RimeSTTProvider(RimeSTTConfig(api_key="k")),
        lambda provider: _drained(provider.transcribe_stream(_one_chunk())),
    ),
    "meta-stt": _opens(
        lambda: MetaSTTProvider(MetaSTTConfig(api_key="k")),
        lambda provider: _drained(provider.transcribe_stream(_one_chunk())),
    ),
    "voxtral-stt": _opens(
        lambda: VoxtralSTTProvider(VoxtralSTTConfig(api_key="k")),
        lambda provider: _drained(provider.transcribe_stream(_one_chunk())),
    ),
    "azure-mai-stt": _opens(
        lambda: AzureMAISTTProvider(
            AzureMAISTTConfig(endpoint="https://mai.example", api_key="k")
        ),
        lambda provider: _drained(provider.transcribe_stream(_one_chunk())),
    ),
    "gemini-transcribe": _opens(
        lambda: GeminiTranscribeProvider(GeminiTranscribeConfig(api_key="k")),
        lambda provider: _drained(provider.transcribe_stream(_one_chunk())),
    ),
    "websocket-avatar": _avatar_feeds,
    "anam-realtime": _anam_realtime_connects,
    "anam-avatar": _anam_avatar_starts,
}

# The ElevenLabs SDK's conversation module, imported by connect(), imports
# websockets' legacy client, which websockets deprecates.
_SDK_READS_A_DEPRECATED_NAME = pytest.mark.filterwarnings(
    "ignore:websockets.legacy is deprecated:DeprecationWarning",
    "ignore:websockets.WebSocketClientProtocol is deprecated:DeprecationWarning",
)
_CASE_MARKS = {"elevenlabs-realtime": _SDK_READS_A_DEPRECATED_NAME}


def _chained(exc: BaseException | None) -> Iterator[BaseException]:
    """*exc*, and each exception its ``__cause__`` and ``__context__`` hold,
    which code reading it can reach."""
    if exc is None:
        return
    yield exc
    yield from _chained(exc.__cause__)
    if exc.__context__ is not exc.__cause__:
        yield from _chained(exc.__context__)


def _assert_no_password(seen: BaseException | None, caplog: pytest.LogCaptureFixture) -> None:
    assert "s3c" not in "".join(traceback.format_exception(seen))
    assert not [exc for exc in _chained(seen) if "s3c" in str(exc)]
    assert "s3c" not in caplog.text


@pytest.mark.parametrize(
    "case", [pytest.param(case, marks=_CASE_MARKS.get(case, ())) for case in _OPENINGS]
)
async def test_a_websocket_refuses_an_unreadable_proxy_without_its_password(
    case: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    url, refusal, _ = _UNREADABLE_PROXIES["path"]
    set_proxy_environment(monkeypatch)
    caplog.set_level(logging.DEBUG)

    try:
        await asyncio.wait_for(_OPENINGS[case](lambda: monkeypatch.setenv("HTTPS_PROXY", url)), 5)
    except Exception as exc:
        seen: list[BaseException | None] = [exc]
    else:
        # The avatar's feed_audio logs the failure, and returns no frames.
        seen = [record.exc_info[1] for record in caplog.records if record.exc_info]

    # Its words reach the caller, in an error of the provider's own or as is.
    assert [exc for exc in seen if refusal in str(exc)]
    for exc in seen:
        _assert_no_password(exc, caplog)


@pytest.mark.parametrize("proxy", list(_UNREADABLE_PROXIES))
async def test_the_websocket_source_refuses_an_unreadable_proxy_without_its_password(
    proxy: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    url, refusal, refused_class = _UNREADABLE_PROXIES[proxy]
    set_proxy_environment(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", url)
    caplog.set_level(logging.DEBUG)
    source = WebSocketSource("wss://vendor.example/ws", channel_id="ws")

    with pytest.raises(refused_class) as refused:
        await source.start(_never_emitted)

    # Of its class still, which a caller may catch.
    assert type(refused.value) is refused_class
    assert str(refused.value) == refusal
    assert (await source.healthcheck()).error == refusal
    _assert_no_password(refused.value, caplog)


async def test_a_reconnecting_websocket_source_reports_an_unreadable_proxy_without_its_password(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Each attempt is refused, put in the health and logged, then retried.
    url, refusal, _ = _UNREADABLE_PROXIES["path"]
    set_proxy_environment(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", url)
    caplog.set_level(logging.DEBUG)
    source = WebSocketSource("wss://vendor.example/ws", channel_id="ws", reconnect=True)

    running = asyncio.create_task(source.start(_never_emitted))
    try:
        async with asyncio.timeout(1):
            while source.status is not SourceStatus.ERROR:
                await asyncio.sleep(0)
        health = await source.healthcheck()
    finally:
        running.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await running

    assert health.error == refusal
    assert f"WebSocket connection lost ({refusal})" in caplog.text
    assert "s3c" not in caplog.text


async def test_what_a_websocket_s_body_raises_reaches_its_exit() -> None:
    """The mask covers the opening alone: what the body of a WebSocket
    opened through it raises reaches the WebSocket's exit, which closes it
    as a failure, and is raised unchanged."""
    exits: list[type[BaseException] | None] = []

    class Socket:
        async def __aenter__(self) -> Socket:
            return self

        async def __aexit__(self, kind: type[BaseException] | None, *rest: object) -> None:
            exits.append(kind)

    with pytest.raises(LookupError, match="in the body"):
        async with masking_url_refusal_on_entry(Socket()):
            raise LookupError("in the body")

    assert exits == [LookupError]
