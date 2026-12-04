"""Tests for AnamAvatarProvider (providers/anam/avatar.py)."""

from __future__ import annotations

import asyncio
import sys
import threading
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

import roomkit.providers.anam.avatar as anam_avatar
from roomkit.providers.anam.avatar import AnamAvatarProvider
from roomkit.providers.anam.config import AnamConfig
from tests.private_module import load_private_copy
from tests.unawaited import never_awaited


def _build_mock_anam() -> MagicMock:
    """Build a mock anam module."""
    mock_anam = MagicMock()
    mock_anam.PersonaConfig = MagicMock(return_value=SimpleNamespace())
    mock_anam.AnamClient = MagicMock(return_value=MagicMock())
    mock_anam.AgentAudioInputConfig = MagicMock(return_value=SimpleNamespace())
    return mock_anam


class _Connection:
    """One connection of the fake SDK: entering it opens a session, exiting
    it closes the session once, however many times it is exited."""

    def __init__(self, sessions: _AnamSessions) -> None:
        self._sessions = sessions
        self._open = False

    async def __aenter__(self) -> SimpleNamespace:
        sessions = self._sessions
        await sessions._wait_if_held("open")
        sessions.opened += 1
        self._open = True
        stream: asyncio.Queue[Any] = asyncio.Queue()
        sessions._streams.append(stream)
        audio = _AudioInput(sessions, sessions.opened)
        return SimpleNamespace(
            create_agent_audio_input_stream=lambda _: audio,
            video_frames=lambda: sessions._read(stream),
        )

    async def __aexit__(self, *exc: object) -> None:
        sessions = self._sessions
        sessions.exits += 1
        await sessions._wait_if_held("close")
        if sessions.fail_close:
            sessions.fail_close = False
            raise RuntimeError("teardown failed for test-key")
        if self._open:
            self._open = False
            sessions.closed += 1


class _AudioInput:
    """A session's audio input: what reaches it lands in the SDK's
    ``audio``, as ``(session, "chunk" or "end")``, sessions counted from 1,
    and each chunk's bytes in ``chunks``, as ``(session, pcm)``.
    As anam 0.12.0's, it stamps a chunk with the turn's sequence number,
    kept in ``numbers``, before the chunk's send, and counts the chunk once
    the send has ended; the end of a turn resets the count once sent."""

    def __init__(self, sessions: _AnamSessions, session: int) -> None:
        self._sessions = sessions
        self._session = session
        self._sequence = 0

    async def send_audio_chunk(self, pcm: bytes) -> None:
        self._sessions.audio.append((self._session, "chunk"))
        self._sessions.chunks.append((self._session, pcm))
        self._sessions.numbers.append(self._sequence)
        await self._sessions._send()
        self._sequence += 1
        self._sessions.audio_sent.set()

    async def end_sequence(self) -> None:
        self._sessions.audio.append((self._session, "end"))
        await self._sessions._send()
        self._sequence = 0
        self._sessions.turn_ended.set()


class _AnamSessions:
    """A fake anam SDK: it counts the sessions opened and closed, the exits
    of its connections and the video streams still read; a frame shown
    reaches the last session's stream. It keeps the persona each client was
    given. ``hold("open")`` holds the next connection, ``hold("end")`` the
    next end of a video stream, ``hold("close")`` the next exit of a
    connection, until ``release()``; ``held`` is set once one is held.
    ``fail_close`` makes the next exit raise, its session left open, and
    ``fail_send`` the next send of audio.
    ``audio`` keeps the audio each session received; ``audio_sent`` is set
    once a chunk is, ``turn_ended`` once the end of a turn is. With
    ``backpressure``, each send waits a turn of the loop, as the websocket's
    does over its high-water mark; ``hold("send")`` holds the next send, and
    ``sends_cut`` counts the sends cancelled midway."""

    def __init__(self) -> None:
        self.opened = 0
        self.closed = 0
        self.exits = 0
        self.audio: list[tuple[int, str]] = []
        self.chunks: list[tuple[int, bytes]] = []
        self.numbers: list[int] = []
        self.backpressure = False
        self.sends_cut = 0
        self.fail_send = False
        self.audio_sent = asyncio.Event()
        self.turn_ended = asyncio.Event()
        self.fail_close = False
        self.reading = 0
        self.personas: list[dict[str, Any]] = []
        self.held = asyncio.Event()
        self._holding: str | None = None
        self._released = asyncio.Event()
        self._streams: list[asyncio.Queue[Any]] = []
        self._contexts: list[Any] = []

    def sdk(self) -> SimpleNamespace:
        return SimpleNamespace(
            PersonaConfig=lambda **fields: fields,
            AnamClient=self._client,
            AgentAudioInputConfig=lambda **fields: fields,
        )

    def hold(self, step: str) -> None:
        self._holding = step

    def release(self) -> None:
        self._released.set()

    async def _send(self) -> None:
        try:
            await self._wait_if_held("send")
        except asyncio.CancelledError:
            self.sends_cut += 1
            raise
        if self.fail_send:
            self.fail_send = False
            raise RuntimeError("send failed for test-key")
        if self.backpressure:
            await asyncio.sleep(0)

    async def _wait_if_held(self, step: str) -> None:
        if self._holding == step:
            self._holding = None
            self.held.set()
            await self._released.wait()

    def _client(self, *, api_key: str, persona_config: dict[str, Any]) -> SimpleNamespace:
        self.personas.append(persona_config)
        return SimpleNamespace(connect=self._kept_connection)

    def _kept_connection(self) -> _Connection:
        """A connection held here, as the SDK's client holds it."""
        context = _Connection(self)
        self._contexts.append(context)
        return context

    async def _read(self, stream: asyncio.Queue[Any]) -> AsyncIterator[Any]:
        self.reading += 1
        try:
            while True:
                yield await stream.get()
        finally:
            self.reading -= 1
            await self._wait_if_held("end")

    def show_frame(self) -> None:
        pixels = SimpleNamespace(tobytes=lambda: bytes(2 * 2 * 3))
        frame = SimpleNamespace(to_ndarray=lambda format: pixels, width=2, height=2)
        self._streams[-1].put_nowait(frame)


class TestAnamAvatarProvider:
    def _make_config(self) -> AnamConfig:
        return AnamConfig(api_key="test-key", avatar_id="av-1")

    def test_constructor(self) -> None:
        mock_anam = _build_mock_anam()
        fakes = {"anam": mock_anam}
        with patch.dict(sys.modules, fakes):
            mod = load_private_copy("roomkit.providers.anam.avatar", fakes)

            provider = mod.AnamAvatarProvider(self._make_config())
            assert provider.name == "anam-cloud"
            assert provider.fps == 25
            assert provider.is_started is False
            assert provider.is_async is True

    def test_custom_fps(self) -> None:
        mock_anam = _build_mock_anam()
        fakes = {"anam": mock_anam}
        with patch.dict(sys.modules, fakes):
            mod = load_private_copy("roomkit.providers.anam.avatar", fakes)

            provider = mod.AnamAvatarProvider(self._make_config(), video_fps=30)
            assert provider.fps == 30

    def test_on_video_callback_registration(self) -> None:
        mock_anam = _build_mock_anam()
        fakes = {"anam": mock_anam}
        with patch.dict(sys.modules, fakes):
            mod = load_private_copy("roomkit.providers.anam.avatar", fakes)

            provider = mod.AnamAvatarProvider(self._make_config())
            cb = MagicMock()
            provider.on_video(cb)
            assert cb in provider._video_callbacks

    @pytest.mark.parametrize(
        ("calls", "opened"),
        [
            ([], 0),
            (["start"], 1),
            # Nothing a second start is given would change the session.
            (["start", "start"], 1),
            (["start", "stop", "start"], 2),
            # A stop after a stop closes nothing again.
            (["start", "stop"], 1),
        ],
        ids=["never-started", "started", "started-twice", "restarted", "stopped"],
    )
    async def test_stop_ends_every_session_however_it_was_started(
        self, calls: list[str], opened: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sessions = _AnamSessions()
        monkeypatch.setattr(anam_avatar, "_anam_mod", sessions.sdk())
        provider = AnamAvatarProvider(self._make_config())
        shown = asyncio.Event()
        provider.on_video(lambda frame: shown.set())
        for call in calls:
            if call == "start":
                await provider.start(b"")
            else:
                await provider.stop()
        if calls[-1:] == ["start"]:
            # The session started last shows its video.
            sessions.show_frame()
            await asyncio.wait_for(shown.wait(), 1)

        await provider.stop()

        assert provider.is_started is False
        assert sessions.opened == sessions.closed == sessions.exits == opened
        assert sessions.reading == 0

    @pytest.mark.parametrize("step", ["end", "close"], ids=["in-video-wait", "in-close"])
    async def test_a_stop_cancelled_midway_leaves_no_session_open(
        self, step: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stop cancelled while it waits for the video to end, or while the
        SDK closes the session, leaves the session to the next start() or
        stop() to close (RMK-2390): it was dropped, open and paid for. The
        audio fed meanwhile reaches no session: it reached that one."""
        sessions = _AnamSessions()
        monkeypatch.setattr(anam_avatar, "_anam_mod", sessions.sdk())
        provider = AnamAvatarProvider(self._make_config())
        await provider.start(b"")
        sessions.hold(step)
        stopping = asyncio.create_task(provider.stop())
        await asyncio.wait_for(sessions.held.wait(), 1)
        stopping.cancel()
        # The stop waits for the video's end before its cancellation lands.
        sessions.release()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(stopping, 1)
        provider.feed_audio(b"\x01\x00")
        provider.end_turn()

        await provider.start(b"")
        provider.feed_audio(b"\x02\x00")
        await asyncio.wait_for(sessions.audio_sent.wait(), 1)
        await provider.stop()

        assert sessions.opened == sessions.closed == 2
        assert sessions.reading == 0
        assert sessions.audio == [(2, "chunk")]

    async def test_audio_fed_from_a_worker_thread_reaches_the_session(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Audio and the end of a turn fed from a worker thread, as an
        AudioVideoChannel's avatar worker feeds them, reach the session
        (RMK-2420): the thread runs no event loop, and both were dropped."""
        sessions = _AnamSessions()
        monkeypatch.setattr(anam_avatar, "_anam_mod", sessions.sdk())
        provider = AnamAvatarProvider(self._make_config())
        await provider.start(b"")

        assert await asyncio.to_thread(provider.feed_audio, b"\x01\x00") == []
        await asyncio.to_thread(provider.end_turn)
        await asyncio.wait_for(sessions.turn_ended.wait(), 1)
        await provider.stop()

        assert sessions.audio == [(1, "chunk"), (1, "end")]

    async def test_audio_a_worker_thread_feeds_as_stop_begins_reaches_no_session(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Audio a worker thread feeds while started, which the loop takes
        once stop() has begun, reaches no session: it is being closed."""
        sessions = _AnamSessions()
        monkeypatch.setattr(anam_avatar, "_anam_mod", sessions.sdk())
        provider = AnamAvatarProvider(self._make_config())
        await provider.start(b"")

        worker = threading.Thread(
            target=lambda: (provider.feed_audio(b"\x01\x00"), provider.end_turn())
        )
        worker.start()
        worker.join()  # the loop is held: what the worker handed it waits
        await provider.stop()  # begins before the loop takes it

        assert sessions.audio == []
        assert sessions.opened == sessions.closed == 1

    def test_audio_fed_once_its_loop_has_closed_is_dropped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Audio fed once the loop the avatar started on has closed is
        dropped, nothing raised and nothing left unawaited (RMK-909)."""
        sessions = _AnamSessions()
        monkeypatch.setattr(anam_avatar, "_anam_mod", sessions.sdk())
        provider = AnamAvatarProvider(self._make_config())
        asyncio.run(provider.start(b""))

        with never_awaited() as unawaited:
            assert provider.feed_audio(b"\x01\x00") == []
            provider.end_turn()

        assert unawaited == []
        assert sessions.audio == []

    @pytest.mark.parametrize("fed_from", ["loop", "worker"])
    async def test_a_turn_s_chunks_are_numbered_in_order_under_backpressure(
        self, fed_from: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A turn's chunks reach the session one at a time, in the order fed,
        then its end, each chunk numbered after the one before (RMK-2427):
        sent side by side, the chunks the websocket held back took a number
        already taken, 0 0 0 0 0 fed on the loop; fed from a worker, a
        number repeated in every run, which one up to the thread's timing."""
        sessions = _AnamSessions()
        monkeypatch.setattr(anam_avatar, "_anam_mod", sessions.sdk())
        provider = AnamAvatarProvider(self._make_config())
        await provider.start(b"")
        sessions.backpressure = True

        def feed() -> None:
            for _ in range(5):
                provider.feed_audio(b"\x01\x00")
            provider.end_turn()

        if fed_from == "worker":
            await asyncio.to_thread(feed)
        else:
            feed()
        await asyncio.wait_for(sessions.turn_ended.wait(), 1)
        await provider.stop()

        assert sessions.numbers == [0, 1, 2, 3, 4]
        assert sessions.audio == [(1, "chunk")] * 5 + [(1, "end")]

    async def test_audio_fed_for_a_session_stopped_before_its_hand_off_is_dropped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Audio a worker thread feeds while the avatar is started, whose
        hand-off reaches the loop once the avatar has stopped and started
        again, is dropped with its session (RMK-2427): it reached the next."""
        sessions = _AnamSessions()
        monkeypatch.setattr(anam_avatar, "_anam_mod", sessions.sdk())
        provider = AnamAvatarProvider(self._make_config())
        await provider.start(b"")
        loop = asyncio.get_running_loop()
        handing_off, go = asyncio.Event(), threading.Event()
        worker = threading.Thread(target=provider.feed_audio, args=(b"\x01\x00",))
        running_loop = asyncio.get_running_loop

        def held_in_the_worker() -> asyncio.AbstractEventLoop:
            # The worker, past its check that the avatar is started, asks
            # which loop it runs on before its hand-off: it is held there, as
            # a thread the system deschedules would be.
            if threading.current_thread() is worker:
                loop.call_soon_threadsafe(handing_off.set)
                go.wait(1)
            return running_loop()

        monkeypatch.setattr(asyncio, "get_running_loop", held_in_the_worker)
        worker.start()
        await asyncio.wait_for(handing_off.wait(), 1)
        await provider.stop()
        await provider.start(b"")
        go.set()
        await asyncio.to_thread(worker.join)
        provider.feed_audio(b"\x02\x00")
        await asyncio.wait_for(sessions.audio_sent.wait(), 1)
        await provider.stop()

        assert sessions.chunks == [(2, b"\x02\x00")]

    async def test_stop_drops_the_audio_queued_behind_a_send_held_back(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stop() while the websocket holds a send back cancels that send
        and drops the audio queued behind it, unsent (RMK-2427): every chunk
        and the end of the turn were sent at once, to the session being
        closed, and the send held back was left pending."""
        sessions = _AnamSessions()
        monkeypatch.setattr(anam_avatar, "_anam_mod", sessions.sdk())
        provider = AnamAvatarProvider(self._make_config())
        await provider.start(b"")
        sessions.hold("send")

        for _ in range(5):
            provider.feed_audio(b"\x01\x00")
        provider.end_turn()
        await asyncio.wait_for(sessions.held.wait(), 1)
        await asyncio.wait_for(provider.stop(), 1)

        assert sessions.audio == [(1, "chunk")]
        assert sessions.sends_cut == 1
        assert sessions.opened == sessions.closed == 1

    async def test_a_failed_close_is_logged_without_the_key(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A session the SDK fails to close is logged, without the key the
        SDK's error may carry, and is not closed again (RMK-2390)."""
        sessions = _AnamSessions()
        monkeypatch.setattr(anam_avatar, "_anam_mod", sessions.sdk())
        provider = AnamAvatarProvider(self._make_config())
        await provider.start(b"")
        sessions.fail_close = True

        with caplog.at_level("WARNING", logger="roomkit.providers.anam"):
            await provider.stop()
            await provider.stop()

        failed = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(failed) == 1
        assert "RuntimeError" in failed[0].getMessage()
        assert "test-key" not in caplog.text
        assert sessions.exits == 1

    async def test_a_failed_send_is_logged_without_the_key_and_the_next_go_out(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A send the SDK fails is logged, by its class alone as a failed
        close is, and the audio fed after it still reaches the session
        (RMK-2427): its error, which may carry the key, was logged whole."""
        sessions = _AnamSessions()
        monkeypatch.setattr(anam_avatar, "_anam_mod", sessions.sdk())
        provider = AnamAvatarProvider(self._make_config())
        await provider.start(b"")
        sessions.fail_send = True

        with caplog.at_level("WARNING"):
            provider.feed_audio(b"\x01\x00")
            provider.feed_audio(b"\x02\x00")
            provider.end_turn()
            await asyncio.wait_for(sessions.turn_ended.wait(), 1)
            await provider.stop()

        assert sessions.audio == [(1, "chunk"), (1, "chunk"), (1, "end")]
        assert "RuntimeError" in caplog.text
        assert "test-key" not in caplog.text

    @pytest.mark.parametrize(
        ("story", "opened", "started"),
        [
            ("two-starts", 1, True),
            ("stop-during-start", 1, False),
            ("start-during-stop", 2, True),
        ],
    )
    async def test_concurrent_starts_and_stops_leave_no_session_open(
        self, story: str, opened: int, started: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """start() and stop() run one at a time (RMK-2390): two starts at
        once opened two sessions, a stop during a start left the session it
        opened running, and a start during a stop had the stop close the
        new session in place of the old one."""
        sessions = _AnamSessions()
        monkeypatch.setattr(anam_avatar, "_anam_mod", sessions.sdk())
        provider = AnamAvatarProvider(self._make_config())
        if story == "start-during-stop":
            await provider.start(b"")
            sessions.hold("end")
            first, then = provider.stop(), provider.start(b"")
        else:
            sessions.hold("open")
            first = provider.start(b"")
            then = provider.start(b"") if story == "two-starts" else provider.stop()
        running = asyncio.create_task(first)
        await asyncio.wait_for(sessions.held.wait(), 1)
        following = asyncio.create_task(then)
        await asyncio.sleep(0)
        sessions.release()
        await asyncio.wait_for(asyncio.gather(running, following), 1)

        assert provider.is_started is started
        assert sessions.reading == int(started)
        await provider.stop()
        assert sessions.opened == sessions.closed == opened
        assert sessions.reading == 0

    @pytest.mark.parametrize("llm_id", [None, "llm-1"])
    async def test_the_persona_is_passthrough_with_the_fields_configured(
        self, llm_id: str | None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sessions = _AnamSessions()
        monkeypatch.setattr(anam_avatar, "_anam_mod", sessions.sdk())
        config = AnamConfig(api_key="test-key", avatar_id="av-1", llm_id=llm_id)
        provider = AnamAvatarProvider(config)

        await provider.start(b"")
        await provider.stop()

        expected = {"enable_audio_passthrough": True, "avatar_id": "av-1"}
        assert sessions.personas == [expected | ({"llm_id": llm_id} if llm_id else {})]

    def test_feed_audio_when_not_started(self) -> None:
        mock_anam = _build_mock_anam()
        fakes = {"anam": mock_anam}
        with patch.dict(sys.modules, fakes):
            mod = load_private_copy("roomkit.providers.anam.avatar", fakes)

            provider = mod.AnamAvatarProvider(self._make_config())
            result = provider.feed_audio(b"\x00" * 100)
            assert result == []
