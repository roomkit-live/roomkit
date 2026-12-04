"""A Deepgram stream opens with the language it was given, and reports what it hears.

``transcribe_stream`` imports the SDK's event types inside the function, so
the stream path needs the optional extra installed.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("deepgram")

from deepgram.core.events import EventType  # noqa: E402

from roomkit.voice.base import AudioChunk  # noqa: E402
from roomkit.voice.stt.deepgram import DeepgramConfig, DeepgramSTTProvider  # noqa: E402


class _Connection:
    """A connection that delivers one result, then closes."""

    def __init__(self, message: Any) -> None:
        self._message = message
        self._input_closed = asyncio.Event()
        self._handlers: dict[Any, Any] = {}

    def on(self, event: Any, handler: Any) -> None:
        self._handlers[event] = handler

    async def start_listening(self) -> None:
        await self._input_closed.wait()
        for message in self._message if isinstance(self._message, list) else [self._message]:
            self._handlers[EventType.MESSAGE](message)
        self._handlers[EventType.CLOSE](None)

    async def send_media(self, _data: bytes) -> None:
        return None

    async def send_close_stream(self) -> None:
        self._input_closed.set()

    async def __aenter__(self) -> _Connection:
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        return None


class _FakeDeepgramModule:
    def __init__(self, message: Any) -> None:
        self._message = message
        self.connect_opts: list[dict[str, Any]] = []

    def AsyncDeepgramClient(self, **_kwargs: Any) -> Any:  # noqa: N802 — SDK name
        module = self

        class _V1:
            @staticmethod
            def connect(**opts: Any) -> _Connection:
                module.connect_opts.append(opts)
                return _Connection(module._message)

        class _Listen:
            v1 = _V1()

        class _Client:
            listen = _Listen()

        return _Client()


def _results_message(transcript: str, *word_languages: str | None) -> SimpleNamespace:
    words = [
        SimpleNamespace(word=w, language=lang)
        for w, lang in zip(transcript.split(), word_languages, strict=False)
    ]
    alt = SimpleNamespace(transcript=transcript, confidence=0.9, words=words)
    return SimpleNamespace(channel=SimpleNamespace(alternatives=[alt]), is_final=True)


def _provider(
    message: Any, language: str = "multi"
) -> tuple[DeepgramSTTProvider, _FakeDeepgramModule]:
    module = _FakeDeepgramModule(message)
    prov = DeepgramSTTProvider.__new__(DeepgramSTTProvider)
    prov._config = DeepgramConfig(api_key="test-key", model="nova-3", language=language)
    prov._dg = module
    prov._client = None
    return prov, module


async def _audio() -> Any:
    yield AudioChunk(data=b"\x00\x00" * 160, sample_rate=16000)


async def _collect(prov: DeepgramSTTProvider, **kwargs: Any) -> list[Any]:
    results = []
    async for result in prov.transcribe_stream(_audio(), **kwargs):
        results.append(result)
    return results


async def test_stream_opens_with_the_override_and_reports_the_language() -> None:
    prov, module = _provider(_results_message("bonjour le monde", "fr", "fr", "fr"))

    results = await asyncio.wait_for(_collect(prov, language="fr-CA"), timeout=5)

    assert module.connect_opts[-1]["language"] == "fr-CA"
    assert [r.text for r in results] == ["bonjour le monde"]
    assert results[0].language == "fr"


async def test_stream_without_override_uses_the_config() -> None:
    prov, module = _provider(_results_message("bonjour", None))

    results = await asyncio.wait_for(_collect(prov), timeout=5)

    assert module.connect_opts[-1]["language"] == "multi"
    assert results[0].language is None


async def test_empty_markers_preserve_the_sample_format_and_drain_stereo() -> None:
    prov, module = _provider(_results_message("bonjour", "fr"))

    async def audio() -> Any:
        yield AudioChunk(data=b"")
        yield AudioChunk(data=bytes(8), channels=2, sample_rate=24000)
        yield AudioChunk(data=b"", is_final=True)

    async with asyncio.timeout(2):
        results = [r async for r in prov.transcribe_stream(audio())]
    assert module.connect_opts[-1]["channels"] == "2"
    assert module.connect_opts[-1]["sample_rate"] == "24000"
    assert [r.text for r in results] == ["bonjour"]


async def test_connection_log_omits_customer_metadata(caplog: pytest.LogCaptureFixture) -> None:
    prov, module = _provider(_results_message("bonjour", "fr"))
    prov._config.extra = ["account:private-fixture"]
    with caplog.at_level("INFO", logger="roomkit.voice.stt.deepgram"):
        await asyncio.wait_for(_collect(prov), timeout=2)
    assert module.connect_opts[-1]["extra"] == ["account:private-fixture"]
    assert "connecting" in caplog.text
    assert "private-fixture" not in caplog.text


@pytest.mark.parametrize(
    ("text", "final", "end"),
    [("one part", True, False), ("last part", True, True), ("", False, True), ("", True, False)],
)
async def test_speech_end_is_independent_of_final_words(text: str, final: bool, end: bool) -> None:
    message = _results_message(text, None)
    message.is_final = final
    message.speech_final = end
    provider, _ = _provider(message)
    results = await asyncio.wait_for(_collect(provider), timeout=5)
    assert [(r.text, r.is_final, r.is_speech_end) for r in results] == (
        [(text, final, end)] if text or end else []
    )


async def test_speech_started_is_an_empty_nonfinal_result() -> None:
    provider, _ = _provider(SimpleNamespace(type="SpeechStarted", channel=[0], timestamp=0.3))
    results = await asyncio.wait_for(_collect(provider), timeout=5)
    assert [(r.text, r.is_final, r.is_speech_start, r.is_speech_end) for r in results] == [
        ("", False, True, False)
    ]


async def test_word_gap_ends_only_its_pending_final_segment_once() -> None:
    def words(end: float, speech_final: bool) -> SimpleNamespace:
        event = _results_message("hello", "en")
        event.channel.alternatives[0].words[0].end = end
        event.speech_final = speech_final
        return event

    def gap(end: float) -> SimpleNamespace:
        return SimpleNamespace(type="UtteranceEnd", last_word_end=end)

    provider, _ = _provider(
        [words(1.5, True), gap(1.5), words(3.5, False), gap(-1), gap(1.5), gap(3.5), gap(3.5)]
    )
    results = await asyncio.wait_for(_collect(provider), timeout=5)
    assert [(r.text, r.is_final, r.is_speech_end) for r in results] == [
        ("hello", True, True),
        ("hello", True, False),
        ("", False, True),
    ]


async def test_stereo_word_gaps_follow_each_channels_own_words() -> None:
    messages = []
    for channel, endpoint in [(0, False), (1, False), (1, True)]:
        event = _results_message("hello", "en")
        event.channel.alternatives[0].words[0].end = 2.5
        event.channel_index = [channel, 2]
        event.speech_final = endpoint
        messages.append(event)
    messages.extend(
        SimpleNamespace(type="UtteranceEnd", channel=[index, 2], last_word_end=2.5)
        for index in [1, 2, 0, 0]
    )
    provider, _ = _provider(messages)
    results = await asyncio.wait_for(_collect(provider), timeout=5)
    assert [(r.text, r.is_speech_end) for r in results] == [
        ("hello", False),
        ("hello", False),
        ("hello", True),
        ("", True),
    ]
