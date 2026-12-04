"""Tests for RealtimeAVBridge (voice/realtime/bridge.py)."""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from roomkit.video.avatar import MockAvatarProvider
from roomkit.video.events import VideoDetectionEvent
from roomkit.video.pipeline.config import VideoPipelineConfig
from roomkit.video.pipeline.filter.mock_face_touch import MockFaceTouchFilter
from roomkit.video.video_frame import VideoFrame
from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.base import VoiceSession, VoiceSessionState
from roomkit.voice.realtime.bridge import RealtimeAVBridge
from roomkit.voice.realtime.mock import MockRealtimeAudioVideoProvider, MockRealtimeProvider


class TestResamplePcm:
    def test_same_rate_passthrough(self) -> None:
        from roomkit.voice.realtime.bridge import resample_pcm

        pcm = np.zeros(160, dtype=np.int16).tobytes()
        result = resample_pcm(pcm, 16000, 16000)
        assert result == pcm

    def test_upsample(self) -> None:
        from roomkit.voice.realtime.bridge import resample_pcm

        # 160 samples at 16kHz -> should become ~480 samples at 48kHz
        pcm = np.zeros(160, dtype=np.int16).tobytes()
        result = resample_pcm(pcm, 16000, 48000)
        # Each sample is 2 bytes (int16)
        result_samples = len(result) // 2
        assert result_samples == 480

    def test_downsample(self) -> None:
        from roomkit.voice.realtime.bridge import resample_pcm

        # 480 samples at 48kHz -> should become ~160 samples at 16kHz
        pcm = np.zeros(480, dtype=np.int16).tobytes()
        result = resample_pcm(pcm, 48000, 16000)
        result_samples = len(result) // 2
        assert result_samples == 160

    def test_empty_input(self) -> None:
        from roomkit.voice.realtime.bridge import resample_pcm

        result = resample_pcm(b"", 16000, 48000)
        assert result == b""


class TestRealtimeAVBridge:
    def test_constructor(self) -> None:
        from roomkit.voice.realtime.bridge import RealtimeAVBridge

        provider = MockRealtimeProvider()
        backend = MockVoiceBackend()
        bridge = RealtimeAVBridge(provider, backend)
        assert bridge._provider is provider
        assert bridge._backend is backend
        assert len(bridge._calls) == 0

    def test_add_video_tap(self) -> None:
        from roomkit.voice.realtime.bridge import RealtimeAVBridge

        provider = MockRealtimeProvider()
        backend = MockVoiceBackend()
        bridge = RealtimeAVBridge(provider, backend)
        tap = MagicMock()
        bridge.add_video_tap(tap)
        assert tap in bridge._video_taps

    async def test_close_empty(self) -> None:
        from roomkit.voice.realtime.bridge import RealtimeAVBridge

        provider = MockRealtimeProvider()
        backend = MockVoiceBackend()
        bridge = RealtimeAVBridge(provider, backend)
        await bridge.close()
        # Provider should be closed
        assert any(c.method == "close" for c in provider.calls)


class _GatedAvatar(MockAvatarProvider):
    """A mock avatar whose start() waits for its gate, when it has one, and
    counts its starts; with *failing*, its first start fails. With
    *failing_once_open* it fails after opening its session, and with
    *opening_first* it opens it before waiting for its gate: the session
    stays open until stop(), as Anam's does. With *stop_error*, its stop()
    raises that error once the session is closed; with a ``stop_gate``, its
    stop() waits for it first, ``stopping`` set as it begins."""

    def __init__(
        self,
        *,
        failing: bool = False,
        failing_once_open: bool = False,
        opening_first: bool = False,
        stop_error: Exception | None = None,
    ) -> None:
        super().__init__()
        self.starting = asyncio.Event()
        self.gate: asyncio.Event | None = None
        self.starts = 0
        self.session_open = False
        self._failing = failing
        self._failing_once_open = failing_once_open
        self._opening_first = opening_first
        self._stop_error = stop_error
        self.stopping = asyncio.Event()
        self.stop_gate: asyncio.Event | None = None

    async def start(self, reference_image: bytes, *, width: int = 512, height: int = 512) -> None:
        self.starts += 1
        self.session_open = self._opening_first
        self.starting.set()
        if self.gate is not None:
            await self.gate.wait()
        if self._failing and self.starts == 1:
            raise ConnectionError("the avatar service refused the session")
        self.session_open = True
        if self._failing_once_open:
            raise ConnectionError("the avatar's audio input was refused")
        await super().start(reference_image, width=width, height=height)

    async def stop(self) -> None:
        self.stopping.set()
        if self.stop_gate is not None:
            await self.stop_gate.wait()
        self.session_open = False
        await super().stop()
        if self._stop_error is not None:
            raise self._stop_error


def _stop_error(fails: bool) -> Exception | None:
    return RuntimeError("the avatar service is gone") if fails else None


def _stop_logged(caplog: pytest.LogCaptureFixture) -> bool:
    """Whether the bridge logged an avatar's stop that failed after a start."""
    return any(
        record.name == "roomkit.voice.realtime.bridge"
        and record.levelno == logging.WARNING
        and "the avatar's stop failed" in record.getMessage()
        for record in caplog.records
    )


class _GatedProvider(MockRealtimeProvider):
    """A mock realtime provider whose connect() waits for its gate, then
    fails on a session disconnected meanwhile, as the mock does, or ends its
    handshake anyway (*lenient*). A session is open from the end of its
    handshake, as an Anam session is, to its disconnect, which waits for
    ``disconnect_gate`` when set, or to its close(), which raises
    *close_error* once every session is closed, as ElevenLabs' raises a
    disconnect's failure."""

    def __init__(self, *, lenient: bool = False, close_error: Exception | None = None) -> None:
        super().__init__()
        self.connecting = asyncio.Event()
        self.gate = asyncio.Event()
        self.gate.set()
        self.disconnecting = asyncio.Event()
        self.disconnect_gate: asyncio.Event | None = None
        self.open_sessions: set[str] = set()
        self._lenient = lenient
        self._close_error = close_error

    async def connect(self, session: VoiceSession, **kwargs: Any) -> None:
        self.connecting.set()
        await self.gate.wait()
        if not (self._lenient and session.state == VoiceSessionState.ENDED):
            await super().connect(session, **kwargs)
        self.open_sessions.add(session.id)

    async def disconnect(self, session: VoiceSession) -> None:
        self.disconnecting.set()
        if self.disconnect_gate is not None:
            await self.disconnect_gate.wait()
        self.open_sessions.discard(session.id)
        await super().disconnect(session)

    async def close(self) -> None:
        self.open_sessions.clear()
        await super().close()
        if self._close_error is not None:
            raise self._close_error


def _call(name: str = "call-1") -> VoiceSession:
    return VoiceSession(id=name, room_id="r", participant_id="p", channel_id="voice")


class TestRealtimeAVBridgeClose:
    """A closed bridge connects no call and leaves its avatar stopped, in
    whatever order connect() and close() run (RMK-2412): a connect() during
    or after close() started the avatar again, a paid session nobody
    stops."""

    async def test_a_connect_after_close_is_refused(self) -> None:
        provider = _GatedProvider()
        avatar = _GatedAvatar()
        bridge = RealtimeAVBridge(provider, MockVoiceBackend(), avatar=avatar)
        await bridge.close()

        with pytest.raises(RuntimeError, match="RealtimeAVBridge is closed"):
            await bridge.connect(_call())

        assert (avatar.starts, avatar.is_started) == (0, False)
        assert not provider.connecting.is_set()

    async def test_a_close_during_the_avatar_s_start_leaves_it_stopped(self) -> None:
        """The call is refused before the provider is asked to connect it,
        and the provider is closed before close() waits for the start."""
        provider = _GatedProvider()
        avatar = _GatedAvatar()
        avatar.gate = asyncio.Event()
        bridge = RealtimeAVBridge(provider, MockVoiceBackend(), avatar=avatar)
        connecting = asyncio.create_task(bridge.connect(_call()))
        await avatar.starting.wait()

        closing = asyncio.create_task(bridge.close())
        await asyncio.sleep(0)
        assert any(c.method == "close" for c in provider.calls)
        avatar.gate.set()
        await asyncio.wait_for(closing, 1)

        with pytest.raises(RuntimeError, match="closed"):
            await asyncio.wait_for(connecting, 1)
        assert not avatar.is_started
        assert not provider.connecting.is_set()

    @pytest.mark.parametrize(
        ("failing", "first_error"),
        [(False, RuntimeError), (True, ConnectionError)],
        ids=["start-succeeds", "start-fails"],
    )
    async def test_connects_racing_a_close_leave_the_avatar_stopped(
        self, failing: bool, first_error: type[Exception]
    ) -> None:
        """Two calls connect, the second while the first starts the avatar,
        and the bridge closes before the start ends: both calls are refused,
        the first with its start's failure where it fails, and the avatar,
        started once, is stopped; the second never starts it once the bridge
        is closing."""
        provider = _GatedProvider()
        avatar = _GatedAvatar(failing=failing)
        avatar.gate = asyncio.Event()
        bridge = RealtimeAVBridge(provider, MockVoiceBackend(), avatar=avatar)
        first = asyncio.create_task(bridge.connect(_call("call-1")))
        await avatar.starting.wait()
        second = asyncio.create_task(bridge.connect(_call("call-2")))
        await asyncio.sleep(0)

        closing = asyncio.create_task(bridge.close())
        await asyncio.sleep(0)
        avatar.gate.set()
        await asyncio.wait_for(closing, 1)

        results = await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 1)
        assert [type(r) for r in results] == [first_error, RuntimeError]
        assert (avatar.starts, avatar.is_started) == (1, False)
        assert not provider.connecting.is_set()

    @pytest.mark.parametrize(
        ("stop_fails", "refusal"),
        [(False, "closed"), (True, "service is gone")],
        ids=["stop-returns", "stop-raises"],
    )
    async def test_a_close_given_up_during_the_avatar_s_start_still_stops_it(
        self, stop_fails: bool, refusal: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """As the SIP Anam examples close the bridge, under a timeout
        (``wait_for(bridge.close(), 5.0)``) an avatar's start can outlast:
        close() gives up behind the start, which then stops the avatar
        itself; the provider is closed before close() waits for it. The
        start having returned, a stop that fails is the error connect()
        raises, as a release's reaches close()'s caller."""
        caplog.set_level(logging.WARNING, logger="roomkit.voice.realtime.bridge")
        provider = _GatedProvider()
        avatar = _GatedAvatar(stop_error=_stop_error(stop_fails))
        avatar.gate = asyncio.Event()
        bridge = RealtimeAVBridge(provider, MockVoiceBackend(), avatar=avatar)
        connecting = asyncio.create_task(bridge.connect(_call()))
        await avatar.starting.wait()

        with pytest.raises(TimeoutError):
            await asyncio.wait_for(bridge.close(), 0.05)
        avatar.gate.set()

        with pytest.raises(RuntimeError, match=refusal):
            await asyncio.wait_for(connecting, 1)
        assert (avatar.starts, avatar.is_started) == (1, False)
        assert any(c.method == "close" for c in provider.calls)
        assert not provider.connecting.is_set()
        assert not _stop_logged(caplog)

    async def test_a_connect_while_close_disconnects_a_call_is_refused(self) -> None:
        """The bridge is closed before close() disconnects its calls: a
        connect() while a disconnect is under way never reaches the
        provider."""
        provider = _GatedProvider()
        provider.disconnect_gate = asyncio.Event()
        bridge = RealtimeAVBridge(provider, MockVoiceBackend(), avatar=_GatedAvatar())
        await bridge.connect(_call("call-1"))
        closing = asyncio.create_task(bridge.close())
        await provider.disconnecting.wait()

        with pytest.raises(RuntimeError, match="RealtimeAVBridge is closed"):
            await bridge.connect(_call("call-2"))
        provider.disconnect_gate.set()
        await asyncio.wait_for(closing, 1)

        connected = [c.args["session_id"] for c in provider.calls if c.method == "connect"]
        assert connected == ["call-1"]
        assert provider.open_sessions == set()

    async def test_a_provider_close_that_raises_still_stops_the_avatar(self) -> None:
        """The error reaches the caller, and the avatar, a paid session, is
        stopped all the same."""
        provider = _GatedProvider(close_error=ConnectionError("socket already gone"))
        avatar = _GatedAvatar()
        bridge = RealtimeAVBridge(provider, MockVoiceBackend(), avatar=avatar)
        await bridge.connect(_call())

        with pytest.raises(ConnectionError, match="socket already gone"):
            await bridge.close()

        assert (avatar.starts, avatar.is_started) == (1, False)

    @pytest.mark.parametrize(
        "close_error",
        [None, ConnectionError("socket already gone")],
        ids=["provider-closes", "provider-close-raises"],
    )
    async def test_a_close_given_up_while_it_disconnects_still_releases_all(
        self, close_error: Exception | None
    ) -> None:
        """A timeout around close() that ends while a disconnect is under way:
        the provider is closed and the avatar stopped all the same, the
        calls left are forgotten, and the caller sees the timeout, whatever
        the provider's close() raises meanwhile."""
        provider = _GatedProvider(close_error=close_error)
        provider.disconnect_gate = asyncio.Event()
        avatar = _GatedAvatar()
        backend = MockVoiceBackend()
        bridge = RealtimeAVBridge(provider, backend, avatar=avatar)
        await bridge.connect(_call("call-1"))
        await bridge.connect(_call("call-2"))

        with pytest.raises(TimeoutError):
            await asyncio.wait_for(bridge.close(), 0.05)

        assert not avatar.is_started
        assert any(c.method == "close" for c in provider.calls)
        assert provider.open_sessions == set()
        # The call close() never reached is no longer bridged: its audio
        # stays out of the closed provider.
        await backend.simulate_audio_received(_call("call-2"), AudioFrame(data=b"\x00\x00"))
        await asyncio.sleep(0)
        assert not any(c.method == "send_audio" for c in provider.calls)

    async def test_a_close_given_up_while_it_disconnects_never_waits_for_a_start(
        self,
    ) -> None:
        """Its timeout ends close() while an avatar start is still under way:
        the start, once it ends, stops the avatar itself."""
        provider = _GatedProvider()
        provider.disconnect_gate = asyncio.Event()
        avatar = _GatedAvatar()
        avatar.gate = asyncio.Event()
        bridge = RealtimeAVBridge(provider, MockVoiceBackend(), avatar=avatar)
        connecting = asyncio.create_task(bridge.connect(_call()))
        await avatar.starting.wait()

        closing = asyncio.create_task(asyncio.wait_for(bridge.close(), 0.05))
        done, _ = await asyncio.wait({closing}, timeout=1)
        avatar.gate.set()

        assert closing in done
        with pytest.raises(TimeoutError):
            closing.result()
        with pytest.raises(RuntimeError, match="closed"):
            await asyncio.wait_for(connecting, 1)
        assert (avatar.starts, avatar.is_started) == (1, False)

    @pytest.mark.parametrize(
        "stop", ["returns", "raises", "cancelled"], ids=lambda stop: f"stop-{stop}"
    )
    @pytest.mark.parametrize("cut", ["while-disconnecting", "while-waiting"])
    async def test_a_start_that_fails_once_the_bridge_closed_ends_its_session(
        self, cut: str, stop: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A close() its timeout ends while the avatar starts, the start then
        failing once its session is open: the start closes that session. A
        stop that fails then is logged: connect() raises the start's error,
        not the stop's. A cancellation during that stop is no stop that
        fails: connect() ends cancelled, and nothing is logged."""
        caplog.set_level(logging.WARNING, logger="roomkit.voice.realtime.bridge")
        provider = _GatedProvider()
        if cut == "while-disconnecting":
            provider.disconnect_gate = asyncio.Event()
        avatar = _GatedAvatar(failing_once_open=True, stop_error=_stop_error(stop == "raises"))
        avatar.gate = asyncio.Event()
        if stop == "cancelled":
            avatar.stop_gate = asyncio.Event()
        bridge = RealtimeAVBridge(provider, MockVoiceBackend(), avatar=avatar)
        connecting = asyncio.create_task(bridge.connect(_call()))
        await avatar.starting.wait()

        closing = asyncio.create_task(asyncio.wait_for(bridge.close(), 0.05))
        done, _ = await asyncio.wait({closing}, timeout=1)
        avatar.gate.set()

        assert closing in done
        with pytest.raises(TimeoutError):
            closing.result()
        if stop == "cancelled":
            await asyncio.wait_for(avatar.stopping.wait(), 1)
            connecting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await connecting
            assert connecting.cancelled()
            assert not _stop_logged(caplog)
            return
        with pytest.raises(ConnectionError, match="audio input"):
            await asyncio.wait_for(connecting, 1)
        assert not avatar.session_open
        assert _stop_logged(caplog) == (stop == "raises")

    @pytest.mark.parametrize("stop_fails", [False, True], ids=["stop-returns", "stop-raises"])
    async def test_a_start_cancelled_once_the_bridge_closed_ends_its_session(
        self, stop_fails: bool, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A close() its timeout ends while the avatar starts, then the start
        cancelled with its session open, as a shutdown cancels the tasks
        left: the start closes that session, and its task ends cancelled, a
        stop that fails then logged."""
        caplog.set_level(logging.WARNING, logger="roomkit.voice.realtime.bridge")
        avatar = _GatedAvatar(opening_first=True, stop_error=_stop_error(stop_fails))
        avatar.gate = asyncio.Event()
        bridge = RealtimeAVBridge(_GatedProvider(), MockVoiceBackend(), avatar=avatar)
        connecting = asyncio.create_task(bridge.connect(_call()))
        await avatar.starting.wait()

        with pytest.raises(TimeoutError):
            await asyncio.wait_for(bridge.close(), 0.05)
        connecting.cancel()

        with pytest.raises(asyncio.CancelledError):
            await connecting
        assert connecting.cancelled()
        assert not avatar.session_open
        assert _stop_logged(caplog) == stop_fails

    async def test_a_close_run_by_a_cancelled_task_raises_and_waits(self) -> None:
        """A shutdown's cleanup: close() awaited by a task already cancelled
        is not itself cancelled. It waits for the avatar's start under way,
        and the provider's error reaches it, where it returned at once with
        the error logged."""
        provider = _GatedProvider(close_error=ConnectionError("socket already gone"))
        avatar = _GatedAvatar()
        gate = avatar.gate = asyncio.Event()
        bridge = RealtimeAVBridge(provider, MockVoiceBackend(), avatar=avatar)
        connecting = asyncio.create_task(bridge.connect(_call()))
        await avatar.starting.wait()
        raised: list[BaseException] = []
        waited: list[bool] = []

        async def serve() -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                try:
                    await bridge.close()
                except ConnectionError as exc:
                    raised.append(exc)
                waited.append(gate.is_set())
                raise

        serving = asyncio.create_task(serve())
        await asyncio.sleep(0)
        serving.cancel()
        await asyncio.sleep(0)
        gate.set()
        await asyncio.gather(serving, return_exceptions=True)

        assert [str(exc) for exc in raised] == ["socket already gone"]
        assert waited == [True]
        assert serving.cancelled()
        with pytest.raises(RuntimeError, match="closed"):
            await asyncio.wait_for(connecting, 1)
        assert (avatar.starts, avatar.is_started) == (1, False)

    @pytest.mark.parametrize("lenient", [False, True], ids=["provider-fails", "provider-connects"])
    async def test_a_close_while_the_provider_connects_refuses_the_call(
        self, lenient: bool
    ) -> None:
        """Whether the provider's handshake fails on the call close()
        disconnected or ends anyway, the call is refused, and a session its
        handshake opened is disconnected: the provider holds none."""
        provider = _GatedProvider(lenient=lenient)
        provider.gate.clear()
        avatar = _GatedAvatar()
        bridge = RealtimeAVBridge(provider, MockVoiceBackend(), avatar=avatar)
        connecting = asyncio.create_task(bridge.connect(_call()))
        await provider.connecting.wait()

        await asyncio.wait_for(bridge.close(), 1)
        provider.gate.set()

        with pytest.raises(RuntimeError, match="closed"):
            await asyncio.wait_for(connecting, 1)
        assert not avatar.is_started
        assert provider.open_sessions == set()

    async def test_calls_connecting_at_once_start_the_avatar_once(self) -> None:
        avatar = _GatedAvatar()
        avatar.gate = asyncio.Event()
        bridge = RealtimeAVBridge(MockRealtimeProvider(), MockVoiceBackend(), avatar=avatar)
        first = asyncio.create_task(bridge.connect(_call("call-1")))
        await avatar.starting.wait()
        second = asyncio.create_task(bridge.connect(_call("call-2")))
        await asyncio.sleep(0)
        avatar.gate.set()

        await asyncio.wait_for(asyncio.gather(first, second), 1)
        await bridge.close()

        assert (avatar.starts, avatar.is_started) == (1, False)


def _frame() -> VideoFrame:
    return VideoFrame(data=b"\xff" * 3, codec="raw_rgb24", width=1, height=1)


def _detection() -> VideoDetectionEvent:
    return VideoDetectionEvent(session=None, kind="face_touch", labels=["cheek"], confidence=1.0)


async def _bridge_with_a_call(
    frames: int, **bridge_kwargs: Any
) -> tuple[RealtimeAVBridge, MockRealtimeAudioVideoProvider, VoiceSession]:
    provider = MockRealtimeAudioVideoProvider()
    filters = [MockFaceTouchFilter({i: [_detection()] for i in range(frames)})]
    bridge = RealtimeAVBridge(
        provider,
        MockVoiceBackend(),
        video_pipeline=VideoPipelineConfig(filters=filters),
        **bridge_kwargs,
    )
    session = await bridge.connect(
        VoiceSession(id="call-1", room_id="r", participant_id="p", channel_id="voice")
    )
    for _ in range(frames):
        await provider.simulate_video(session, _frame())
    return bridge, provider, session


class TestRealtimeAVBridgeVideoPipeline:
    """The bridge owns the video pipeline it builds: its filters' detections
    do not pile up, a call's end resets the call's state, close() closes it."""

    async def test_filter_detections_do_not_pile_up(self) -> None:
        bridge, _, session = await _bridge_with_a_call(frames=3)

        assert bridge._video_pipeline.drain_events(session.id) == []
        await bridge.close()

    async def test_a_call_end_resets_its_video_state(self) -> None:
        bridge, _, session = await _bridge_with_a_call(frames=1)

        await bridge.disconnect(session.id)

        assert session.id not in bridge._video_pipeline._filter_contexts
        assert session.id not in bridge._video_pipeline._sessions
        await bridge.close()

    async def test_close_closes_the_video_pipeline(self) -> None:
        bridge, _, _ = await _bridge_with_a_call(frames=1)

        await bridge.close()

        assert bridge._video_pipeline._closed


class TestRealtimeAVBridgeVideoDetections:
    """``on_video_detection`` receives what the video filters detect, each
    detection carrying the call it was seen on."""

    async def test_each_detection_reaches_the_callback_with_its_call(self) -> None:
        seen: list[VideoDetectionEvent] = []
        bridge, _, session = await _bridge_with_a_call(frames=2, on_video_detection=seen.append)

        assert [event.kind for event in seen] == ["face_touch", "face_touch"]
        assert all(event.session is session for event in seen)
        await bridge.close()

    async def test_an_async_callback_is_awaited(self) -> None:
        seen: list[VideoDetectionEvent] = []

        async def on_detection(event: VideoDetectionEvent) -> None:
            await asyncio.sleep(0)
            seen.append(event)

        bridge, _, _ = await _bridge_with_a_call(frames=1, on_video_detection=on_detection)
        for _ in range(5):
            await asyncio.sleep(0)

        assert len(seen) == 1
        await bridge.close()

    async def test_a_failing_callback_does_not_stop_the_video(self) -> None:
        def on_detection(event: VideoDetectionEvent) -> None:
            raise RuntimeError("consumer down")

        tap = MagicMock()
        provider = MockRealtimeAudioVideoProvider()
        bridge = RealtimeAVBridge(
            provider,
            MockVoiceBackend(),
            video_pipeline=VideoPipelineConfig(filters=[MockFaceTouchFilter({0: [_detection()]})]),
            on_video_detection=on_detection,
        )
        bridge.add_video_tap(tap)
        session = await bridge.connect(
            VoiceSession(id="call-1", room_id="r", participant_id="p", channel_id="voice")
        )

        await provider.simulate_video(session, _frame())

        tap.assert_called_once()
        await bridge.close()

    async def test_a_callback_returning_a_future_does_not_stop_the_video(self) -> None:
        loop = asyncio.get_running_loop()
        done = loop.create_future()

        def on_detection(event: VideoDetectionEvent) -> asyncio.Future[None]:
            done.set_result(None)
            return done

        tap = MagicMock()
        provider = MockRealtimeAudioVideoProvider()
        bridge = RealtimeAVBridge(
            provider,
            MockVoiceBackend(),
            video_pipeline=VideoPipelineConfig(filters=[MockFaceTouchFilter({0: [_detection()]})]),
            on_video_detection=on_detection,
        )
        bridge.add_video_tap(tap)
        session = await bridge.connect(
            VoiceSession(id="call-1", room_id="r", participant_id="p", channel_id="voice")
        )

        await provider.simulate_video(session, _frame())

        tap.assert_called_once()
        await bridge.close()
