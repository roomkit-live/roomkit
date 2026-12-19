"""Tests for RealtimeAVBridge (voice/realtime/bridge.py)."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable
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
from roomkit.voice.backends._sip_types import log_fire_and_forget_exception
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.base import VoiceSession, VoiceSessionState
from roomkit.voice.realtime import bridge as bridge_module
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
    stop() waits for it first, ``stopping`` set as it begins. ``show(frame)``
    hands a frame to the callbacks of ``on_video``."""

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
        self._video_callbacks: list[Callable[[VideoFrame], Any]] = []

    def on_video(self, callback: Callable[[VideoFrame], Any]) -> None:
        self._video_callbacks.append(callback)

    def show(self, frame: VideoFrame) -> None:
        for callback in self._video_callbacks:
            callback(frame)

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
    disconnect's failure. With *connect_error*, connect() raises it once its
    gate opens; with *disconnect_error*, disconnect() raises it once the
    session is closed. With *opening_first*, a session is open from the
    start of connect(), as a WebRTC session the vendor opens before its
    handshake ends. With *swallowing*, a cancellation of connect() while it
    waits for its gate is swallowed and the handshake goes on, as some
    SDKs' do."""

    def __init__(
        self,
        *,
        lenient: bool = False,
        close_error: Exception | None = None,
        connect_error: Exception | None = None,
        disconnect_error: Exception | None = None,
        opening_first: bool = False,
        swallowing: bool = False,
    ) -> None:
        super().__init__()
        self.connecting = asyncio.Event()
        self.gate = asyncio.Event()
        self.gate.set()
        self.disconnecting = asyncio.Event()
        self.disconnect_gate: asyncio.Event | None = None
        self.open_sessions: set[str] = set()
        self._lenient = lenient
        self._close_error = close_error
        self._connect_error = connect_error
        self._disconnect_error = disconnect_error
        self._opening_first = opening_first
        self._swallowing = swallowing

    async def connect(self, session: VoiceSession, **kwargs: Any) -> None:
        if self._opening_first:
            self.open_sessions.add(session.id)
        self.connecting.set()
        try:
            await self.gate.wait()
        except asyncio.CancelledError:
            if not self._swallowing:
                raise
        if self._connect_error is not None:
            raise self._connect_error
        if not (self._lenient and session.state == VoiceSessionState.ENDED):
            await super().connect(session, **kwargs)
        self.open_sessions.add(session.id)

    async def disconnect(self, session: VoiceSession) -> None:
        self.disconnecting.set()
        if self.disconnect_gate is not None:
            await self.disconnect_gate.wait()
        self.open_sessions.discard(session.id)
        await super().disconnect(session)
        if self._disconnect_error is not None:
            raise self._disconnect_error

    async def close(self) -> None:
        self.open_sessions.clear()
        await super().close()
        if self._close_error is not None:
            raise self._close_error


def _call(name: str = "call-1") -> VoiceSession:
    return VoiceSession(id=name, room_id="r", participant_id="p", channel_id="voice")


_CALLER = "+15145550123"  # a caller's number reaches no record above DEBUG (RMK-2589)


def _call_from_a_number() -> VoiceSession:
    call = _call()
    call.metadata["caller"] = _CALLER
    return call


async def _connect_hung_up_meanwhile(
    bridge: RealtimeAVBridge, provider: _GatedProvider, backend: MockVoiceBackend
) -> tuple[asyncio.Task[VoiceSession], asyncio.Event]:
    """Connect a call that hangs up while *provider*, a lenient one,
    connects it, the hang-up's disconnect run; the connect then ends, its
    session open. Return the connect() task once the bridge disconnects
    that session, and the gate that disconnect waits for."""
    provider.gate = asyncio.Event()
    call = _call()
    task = asyncio.create_task(bridge.connect(call))
    await provider.connecting.wait()
    await backend.simulate_client_disconnected(call)
    await asyncio.wait_for(provider.disconnecting.wait(), 1)
    provider.disconnecting.clear()
    disconnect_gate = asyncio.Event()
    provider.disconnect_gate = disconnect_gate
    provider.gate.set()
    await asyncio.wait_for(provider.disconnecting.wait(), 1)
    return task, disconnect_gate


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
        await asyncio.wait_for(closing, 10)

        with pytest.raises(RuntimeError, match="closed"):
            await asyncio.wait_for(connecting, 10)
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
        await asyncio.wait_for(closing, 10)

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
            await asyncio.wait_for(connecting, 10)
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
        await asyncio.wait_for(closing, 10)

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
            await asyncio.wait_for(connecting, 10)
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
        not the stop's. A cancellation during that stop waits for it, so
        that the session still closes, and is no stop that fails: connect()
        ends cancelled, and nothing is logged."""
        caplog.set_level(logging.WARNING, logger="roomkit.voice.realtime.bridge")
        provider = _GatedProvider()
        if cut == "while-disconnecting":
            provider.disconnect_gate = asyncio.Event()
        avatar = _GatedAvatar(failing_once_open=True, stop_error=_stop_error(stop == "raises"))
        avatar.gate = asyncio.Event()
        stop_gate = asyncio.Event()
        if stop == "cancelled":
            avatar.stop_gate = stop_gate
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
            await asyncio.sleep(0)
            stop_gate.set()
            with pytest.raises(asyncio.CancelledError):
                await connecting
            assert connecting.cancelled()
            assert not avatar.session_open
            assert not _stop_logged(caplog)
            return
        with pytest.raises(ConnectionError, match="audio input"):
            await asyncio.wait_for(connecting, 10)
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
            await asyncio.wait_for(connecting, 10)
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
            await asyncio.wait_for(connecting, 10)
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

    @pytest.mark.parametrize(
        ("stopper", "cancels", "stop_fails"),
        [("close", 1, False), ("close", 2, True), ("connect", 1, True), ("connect", 2, False)],
        ids=[
            "close-cancelled-once",
            "close-cancelled-twice-stop-raises",
            "connect-cancelled-once-stop-raises",
            "connect-cancelled-twice",
        ],
    )
    async def test_a_cancellation_during_the_avatar_s_stop_waits_for_it(
        self, stopper: str, cancels: int, stop_fails: bool, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Cut midway, the avatar's stop would leave its paid session open:
        a task cancelled while it stops the avatar, once or twice, as a
        timeout then a shutdown cancel it, waits for the stop, then ends
        cancelled, a stop that fails then logged. The task is close(), or a
        connect() whose start returned once close() gave up waiting for
        it."""
        caplog.set_level(logging.WARNING, logger="roomkit.voice.realtime.bridge")
        avatar = _GatedAvatar(stop_error=_stop_error(stop_fails))
        stop_gate = asyncio.Event()
        avatar.stop_gate = stop_gate
        bridge = RealtimeAVBridge(_GatedProvider(), MockVoiceBackend(), avatar=avatar)
        if stopper == "close":
            await bridge.connect(_call())
            stopping = asyncio.create_task(bridge.close())
        else:
            start_gate = asyncio.Event()
            avatar.gate = start_gate
            stopping = asyncio.create_task(bridge.connect(_call()))
            await avatar.starting.wait()
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(bridge.close(), 0.05)
            start_gate.set()
        await asyncio.wait_for(avatar.stopping.wait(), 1)

        for _ in range(cancels):
            stopping.cancel()
            await asyncio.sleep(0)
        assert not stopping.done()
        stop_gate.set()

        with pytest.raises(asyncio.CancelledError):
            await stopping
        assert stopping.cancelled()
        assert (avatar.session_open, avatar.is_started) == (False, False)
        assert _stop_logged(caplog) == stop_fails

    @pytest.mark.parametrize(
        "cancelled",
        [
            "during-close-s-stop",
            "before-close-s-stop",
            "before-the-start-s-stop",
            "before-the-rollback-s-disconnect",
            "during-a-hung-up-call-s-disconnect",
        ],
    )
    async def test_a_stalled_release_is_cut_after_its_grace(
        self,
        cancelled: str,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A cancelled task waits for a release a grace at most, so that a
        stalled avatar or provider hangs no close: the avatar's stop,
        cancelled before it (close() cut while it disconnects a call, a
        connect() cut during a start close() gave up on) or during it, and
        the provider's disconnect of a connect() cut during the provider's
        connect, or of a call hung up meanwhile, cut during it. The task
        ends cancelled, the release cut and logged, nothing of it left
        running."""
        monkeypatch.setattr(bridge_module, "_RELEASE_GRACE_S", 0.02)
        caplog.set_level(logging.WARNING, logger="roomkit.voice.realtime.bridge")
        provider = _GatedProvider(lenient=True)
        avatar = _GatedAvatar(opening_first=True)
        avatar.stop_gate = asyncio.Event()
        backend = MockVoiceBackend()
        bridge = RealtimeAVBridge(provider, backend, avatar=avatar)
        if cancelled == "before-the-start-s-stop":
            avatar.gate = asyncio.Event()
            task = asyncio.create_task(bridge.connect(_call()))
            await avatar.starting.wait()
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(bridge.close(), 0.05)
        elif cancelled == "before-the-rollback-s-disconnect":
            provider.gate = asyncio.Event()
            provider.disconnect_gate = asyncio.Event()
            task = asyncio.create_task(bridge.connect(_call()))
            await provider.connecting.wait()
        elif cancelled == "during-a-hung-up-call-s-disconnect":
            task, _ = await _connect_hung_up_meanwhile(bridge, provider, backend)
        else:
            await bridge.connect(_call())
            reached = avatar.stopping
            if cancelled == "before-close-s-stop":
                provider.disconnect_gate = asyncio.Event()
                reached = provider.disconnecting
            task = asyncio.create_task(bridge.close())
            await asyncio.wait_for(reached.wait(), 1)
        task.cancel()

        done, _ = await asyncio.wait({task}, timeout=1)
        await asyncio.sleep(0)

        assert task in done
        assert task.cancelled()
        assert "outlasted" in caplog.text
        assert asyncio.all_tasks() == {asyncio.current_task()}

    async def test_a_second_cancellation_does_not_renew_the_grace(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The grace runs from the first cancellation: on the loop's clock,
        made a fake one a driver moves 0.01 s a turn, a stalled stop of a
        close() cancelled at 0 then at 0.9 is cut at 1.0, where a grace
        renewed by the second would cut it at 1.9."""
        caplog.set_level(logging.WARNING, logger="roomkit.voice.realtime.bridge")
        monkeypatch.setattr(bridge_module, "_RELEASE_GRACE_S", 1.0)
        avatar = _GatedAvatar()
        avatar.stop_gate = asyncio.Event()
        bridge = RealtimeAVBridge(_GatedProvider(), MockVoiceBackend(), avatar=avatar)
        await bridge.connect(_call())
        now = [0.0]
        monkeypatch.setattr(asyncio.get_running_loop(), "time", lambda: now[0])
        closing = asyncio.create_task(bridge.close())
        await avatar.stopping.wait()
        closing.cancel()

        ended_at = None
        for turn in range(1, 400):
            await asyncio.sleep(0)
            now[0] = turn / 100
            if turn == 90:
                closing.cancel()
            if closing.done():
                ended_at = now[0]
                break

        assert closing.cancelled()
        assert ended_at is not None and 1.0 <= ended_at < 1.1
        assert "outlasted" in caplog.text


class TestRealtimeAVBridgeFailedConnect:
    """A call that does not connect leaves nothing registered."""

    @pytest.mark.parametrize(
        ("step", "failure", "disconnect_fails"),
        [
            ("avatar", "fails", False),
            ("avatar", "cancelled", False),
            ("provider", "fails", False),
            ("provider", "fails", True),
            ("provider", "cancelled", True),
        ],
        ids=[
            "avatar-fails",
            "avatar-cancelled",
            "provider-fails",
            "provider-fails-disconnect-raises",
            "provider-cancelled-disconnect-raises",
        ],
    )
    async def test_a_call_that_does_not_connect_is_forgotten(
        self,
        step: str,
        failure: str,
        disconnect_fails: bool,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Left registered, a call whose connect failed or was cancelled with
        the bridge open would still send its caller's audio to the provider,
        and its hang-up would call ``on_call_ended``. A provider session
        whose connect was under way is disconnected once, as the call is
        forgotten; a disconnect that fails then is logged, and connect()
        raises the connect's error, or ends cancelled."""
        caplog.set_level(logging.WARNING, logger="roomkit.voice.realtime.bridge")
        refused = ConnectionError("the provider refused the call")
        provider = _GatedProvider(
            connect_error=refused if (step, failure) == ("provider", "fails") else None,
            disconnect_error=RuntimeError("socket already gone") if disconnect_fails else None,
        )
        avatar = _GatedAvatar(failing=(step, failure) == ("avatar", "fails"))
        backend = MockVoiceBackend()
        ended: list[str] = []
        bridge = RealtimeAVBridge(
            provider, backend, avatar=avatar, on_call_ended=lambda sid, *_: ended.append(sid)
        )
        call = _call()
        if failure == "cancelled":
            gate = asyncio.Event()
            if step == "avatar":
                avatar.gate = gate
            else:
                provider.gate = gate
            connecting = asyncio.create_task(bridge.connect(call))
            await (avatar.starting if step == "avatar" else provider.connecting).wait()
            connecting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await connecting
        else:
            with pytest.raises(ConnectionError, match="refused"):
                await bridge.connect(call)
        disconnected = [c.args["session_id"] for c in provider.calls if c.method == "disconnect"]

        await backend.simulate_audio_received(call, AudioFrame(data=b"\x00\x00"))
        await asyncio.sleep(0)
        await backend.simulate_client_disconnected(call)
        await bridge.close()

        assert provider.sent_audio == []
        assert ended == []
        assert disconnected == (["call-1"] if step == "provider" else [])
        assert ("the provider's disconnect failed" in caplog.text) == disconnect_fails
        assert [c.args["session_id"] for c in provider.calls if c.method == "disconnect"] == (
            disconnected
        )

    async def test_a_call_hung_up_while_the_provider_connects_ends_once(self) -> None:
        """The hang-up ends the call: it disconnects the provider session and
        calls ``on_call_ended``. The connect failing then, as a provider's
        fails on a session closed under it, disconnects nothing more."""
        provider = _GatedProvider(connect_error=ConnectionError("the session was closed"))
        provider.gate = asyncio.Event()
        backend = MockVoiceBackend()
        ended: list[str] = []
        bridge = RealtimeAVBridge(
            provider, backend, on_call_ended=lambda sid, *_: ended.append(sid)
        )
        call = _call()
        connecting = asyncio.create_task(bridge.connect(call))
        await provider.connecting.wait()

        await backend.simulate_client_disconnected(call)
        provider.gate.set()
        with pytest.raises(ConnectionError, match="closed"):
            await connecting
        await bridge.close()

        assert ended == ["call-1"]
        disconnected = [c.args["session_id"] for c in provider.calls if c.method == "disconnect"]
        assert disconnected == ["call-1"]

    async def test_a_hung_up_call_s_session_is_closed_once_connected(self) -> None:
        """A provider whose connect ends after the caller hung up holds a
        session open, which the bridge disconnects. connect() cancelled
        during that disconnect waits for it, then ends cancelled: cut
        midway, it would leave the session open, and the call forgotten,
        nothing else would close it."""
        provider = _GatedProvider(lenient=True)
        backend = MockVoiceBackend()
        bridge = RealtimeAVBridge(provider, backend)
        connecting, disconnect_gate = await _connect_hung_up_meanwhile(bridge, provider, backend)

        connecting.cancel()
        await asyncio.sleep(0)
        assert not connecting.done()
        disconnect_gate.set()
        with pytest.raises(asyncio.CancelledError):
            await connecting

        assert provider.open_sessions == set()
        await bridge.close()

    async def test_a_hung_up_call_s_failed_disconnect_reaches_connect_s_caller(self) -> None:
        """The disconnect of a call hung up while the provider connected it
        fails, connect() not cancelled: connect() raises its error, the one
        sign that the session may be left open."""
        provider = _GatedProvider(lenient=True, disconnect_error=ConnectionError("gone"))
        backend = MockVoiceBackend()
        bridge = RealtimeAVBridge(provider, backend)
        connecting, disconnect_gate = await _connect_hung_up_meanwhile(bridge, provider, backend)

        disconnect_gate.set()

        with pytest.raises(ConnectionError, match="gone"):
            await connecting
        await bridge.close()

    @pytest.mark.parametrize("stalled", [True, False], ids=["stalled", "ending"])
    async def test_a_swallowed_cancellation_bounds_a_hung_up_call_s_disconnect(
        self, stalled: bool, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """connect() cancelled while the provider connects a call hung up
        meanwhile, the provider swallowing the cancellation and ending its
        handshake: the bridge's disconnect of that session gets its grace
        from that cancellation, so that a stalled one, cut and logged, hangs
        no connect(); one that ends within it closes the session. connect()
        then returns the provider's session, as the provider's connect
        returned, the task's cancellation left requested: the bridge
        neither raises it nor withdraws it."""
        grace = 0.02 if stalled else 1.0
        monkeypatch.setattr(bridge_module, "_RELEASE_GRACE_S", grace)
        caplog.set_level(logging.WARNING, logger="roomkit.voice.realtime.bridge")
        provider = _GatedProvider(lenient=True, swallowing=True)
        provider.gate = asyncio.Event()
        backend = MockVoiceBackend()
        bridge = RealtimeAVBridge(provider, backend)
        call = _call()
        connecting = asyncio.create_task(bridge.connect(call))
        await provider.connecting.wait()
        await backend.simulate_client_disconnected(call)
        await asyncio.wait_for(provider.disconnecting.wait(), 1)
        provider.disconnecting.clear()
        disconnect_gate = asyncio.Event()
        provider.disconnect_gate = disconnect_gate

        connecting.cancel()
        await asyncio.wait_for(provider.disconnecting.wait(), 1)
        if not stalled:
            disconnect_gate.set()
        done, _ = await asyncio.wait({connecting}, timeout=1)

        assert connecting in done
        session = connecting.result()
        assert (session.id, session.channel_id) == ("call-1", "realtime-av-bridge")
        assert connecting.cancelling() == 1
        assert ("the provider's disconnect outlasted" in caplog.text) is stalled
        if not stalled:
            assert provider.open_sessions == set()
        await bridge.close()

    @pytest.mark.parametrize("taker", ["hang-up", "close"])
    async def test_a_call_whose_connect_rolls_back_is_already_forgotten(self, taker: str) -> None:
        """While the bridge disconnects the session of a provider connect
        that failed, the call is forgotten already: its caller's audio
        reaches nothing, and a hang-up or close() neither disconnects the
        session a second time nor reports the end of a call that never
        connected."""
        provider = _GatedProvider(connect_error=ConnectionError("refused"))
        provider.disconnect_gate = asyncio.Event()
        backend = MockVoiceBackend()
        ended: list[str] = []
        bridge = RealtimeAVBridge(
            provider, backend, on_call_ended=lambda sid, *_: ended.append(sid)
        )
        call = _call()
        connecting = asyncio.create_task(bridge.connect(call))
        await asyncio.wait_for(provider.disconnecting.wait(), 1)

        await backend.simulate_audio_received(call, AudioFrame(data=b"\x00\x00"))
        await asyncio.sleep(0)
        if taker == "hang-up":
            await backend.simulate_client_disconnected(call)
            closing = None
        else:
            closing = asyncio.create_task(bridge.close())
            await asyncio.sleep(0)
        provider.disconnect_gate.set()
        with pytest.raises(ConnectionError, match="refused"):
            await connecting
        await (closing if closing is not None else bridge.close())

        assert provider.sent_audio == []
        assert ended == []
        disconnected = [c.args["session_id"] for c in provider.calls if c.method == "disconnect"]
        assert disconnected == ["call-1"]

    async def test_a_connect_cancelled_twice_during_its_rollback_closes_the_session(
        self,
    ) -> None:
        """A connect() cancelled during the provider's connect, whose session
        is open already, then again while the bridge disconnects that
        session: the disconnect runs to its end, then connect() ends
        cancelled. Cut midway, it would leave the session open, and the
        caller's hang-up, the call forgotten, would not close it."""
        provider = _GatedProvider(opening_first=True)
        provider.gate = asyncio.Event()
        disconnect_gate = asyncio.Event()
        provider.disconnect_gate = disconnect_gate
        backend = MockVoiceBackend()
        bridge = RealtimeAVBridge(provider, backend)
        call = _call()
        connecting = asyncio.create_task(bridge.connect(call))
        await provider.connecting.wait()

        connecting.cancel()
        await asyncio.wait_for(provider.disconnecting.wait(), 1)
        connecting.cancel()
        await asyncio.sleep(0)
        assert not connecting.done()
        disconnect_gate.set()
        with pytest.raises(asyncio.CancelledError):
            await connecting
        await backend.simulate_client_disconnected(call)

        assert connecting.cancelled()
        assert provider.open_sessions == set()
        await bridge.close()

    async def test_a_call_that_does_not_connect_leaves_no_video_state(self) -> None:
        """The avatar's frames go through the video pipeline for each call,
        one still connecting included: the last call failing to connect
        resets the avatar's state there, as the last call's end does."""
        provider = _GatedProvider(connect_error=ConnectionError("refused"))
        provider.gate = asyncio.Event()
        avatar = _GatedAvatar()
        bridge = RealtimeAVBridge(
            provider,
            MockVoiceBackend(),
            avatar=avatar,
            video_pipeline=VideoPipelineConfig(filters=[MockFaceTouchFilter({})]),
        )
        connecting = asyncio.create_task(bridge.connect(_call()))
        await provider.connecting.wait()
        avatar.show(_frame())
        pipeline = bridge._video_pipeline
        assert pipeline is not None and "avatar" in pipeline._sessions

        provider.gate.set()
        with pytest.raises(ConnectionError, match="refused"):
            await connecting

        assert "avatar" not in pipeline._sessions
        assert "avatar" not in pipeline._filter_contexts
        await bridge.close()


class _IdKeyedProvider(MockRealtimeProvider):
    """A provider that keys its connections by session id, as Anam's and
    OpenAI's realtime do. Each connect() opens the next connection,
    ``conn1``, ``conn2``…, registered under its session's id once its
    handshake ends, in the place of any; disconnect() closes the one
    registered under the id once its own close ends, after
    ``disconnect_gate`` when set, or the gate ``hold_disconnect()`` queued
    for it. A connect() waits for its handshake's gate when ``hold()``
    queued one; with *connect_error*, a held one raises it once its gate
    opens."""

    def __init__(self, *, connect_error: Exception | None = None) -> None:
        super().__init__()
        self.connecting = asyncio.Event()
        self.disconnect_gate: asyncio.Event | None = None
        self.handshakes = 0
        self.disconnects = 0
        self.most_at_once = 0
        self.connections: dict[str, str] = {}
        self.opened: list[str] = []
        self.closed: list[str] = []
        self.audio_to: list[str] = []
        self._under_way = 0
        self._held: list[asyncio.Event] = []
        self._held_disconnects: list[asyncio.Event] = []
        self._connect_error = connect_error

    def hold(self) -> asyncio.Event:
        """Hold the next connect()'s handshake until the gate returned opens."""
        gate = asyncio.Event()
        self._held.append(gate)
        return gate

    def hold_disconnect(self) -> asyncio.Event:
        """Hold the next disconnect() until the gate returned opens."""
        gate = asyncio.Event()
        self._held_disconnects.append(gate)
        return gate

    async def connect(self, session: VoiceSession, **kwargs: Any) -> None:
        self.handshakes += 1
        name = f"conn{self.handshakes}"
        gate = self._held.pop(0) if self._held else None
        self._under_way += 1
        self.most_at_once = max(self.most_at_once, self._under_way)
        self.connecting.set()
        try:
            if gate is not None:
                await gate.wait()
                if self._connect_error is not None:
                    raise self._connect_error
        finally:
            self._under_way -= 1
        self.opened.append(name)
        self.connections[session.id] = name

    async def disconnect(self, session: VoiceSession) -> None:
        self.disconnects += 1
        gate = self._held_disconnects.pop(0) if self._held_disconnects else self.disconnect_gate
        if gate is not None:
            await gate.wait()
        name = self.connections.pop(session.id, None)
        if name is not None:
            self.closed.append(name)

    async def send_audio(self, session: VoiceSession, audio: bytes) -> None:
        self.audio_to.append(self.connections.get(session.id, "nothing"))

    def leaked(self) -> list[str]:
        """The connections open that no session id reaches any more."""
        reached = set(self.connections.values())
        return [name for name in self.opened if name not in self.closed and name not in reached]


async def _loop_turns() -> None:
    """Let the tasks ready to run take a few steps."""
    for _ in range(5):
        await asyncio.sleep(0)


class TestRealtimeAVBridgeOneConnectPerSession:
    """The connects of one session id run one at a time (RMK-2449). A
    provider keys a session by its id: two handshakes of one id racing, the
    later one to end took the other's place, and the connection it replaced
    was left open, a paid session nobody closes."""

    @pytest.mark.parametrize("first_ends", ["connects-late", "fails", "cancelled"])
    async def test_a_new_call_of_a_hung_up_call_s_session_waits_for_its_connect(
        self, first_ends: str
    ) -> None:
        """A caller hangs up while the provider connects their call and
        calls again on the same session id. The new call's handshake begins
        once the first call's connect has ended: failed, cancelled, or
        connected late and its session disconnected. The new call then has
        its own connection: its audio reaches it, it is handed to
        ``on_call``, and its hang-up closes it. Before, the first call's
        late handshake took the new call's place: the new call's audio went
        to the first call's connection, and its own was left open."""
        connect_error = ConnectionError("handshake refused") if first_ends == "fails" else None
        provider = _IdKeyedProvider(connect_error=connect_error)
        backend = _AnsweringBackend()
        handed: list[str] = []
        ended: list[str] = []
        RealtimeAVBridge(
            provider,
            backend,
            on_call=lambda session: handed.append(session.id),
            on_call_ended=lambda sid, *_: ended.append(sid),
        )
        handshake = provider.hold()
        first = backend.answer(_call())
        await asyncio.wait_for(provider.connecting.wait(), 1)
        await backend.simulate_client_disconnected(_call())
        await _loop_turns()
        second = backend.answer(_call())
        await _loop_turns()

        if first_ends == "cancelled":
            first.cancel()
        else:
            # The first call's session, connected late, is disconnected
            # slowly: the new call waits for that release too.
            provider.disconnect_gate = asyncio.Event()
            handshake.set()
            await _loop_turns()
            provider.disconnect_gate.set()
        await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 1)
        await backend.simulate_audio_received(_call(), AudioFrame(data=b"\x00\x00"))
        await asyncio.sleep(0)
        await backend.simulate_client_disconnected(_call())
        await _loop_turns()

        assert provider.audio_to == ["conn2"]
        assert provider.leaked() == []
        assert provider.closed == provider.opened
        assert handed == ["call-1"]
        assert ended == ["call-1", "call-1"]
        assert provider.most_at_once == 1

    @pytest.mark.parametrize("ended_by", ["caller", "application", "backend"])
    async def test_a_new_call_of_a_session_waits_for_its_ended_call_s_disconnect(
        self, ended_by: str
    ) -> None:
        """A connected call ends, and its caller calls again on the same
        session id while the provider disconnects the ended call's session.
        The new call's handshake begins once that disconnect has ended: its
        audio then reaches its own connection, and its hang-up closes it.
        The call ends by its caller's hang-up, by the application's
        ``disconnect()``, or as the provider's audio finds the backend's
        session gone. Before, the new call connected at once, and the
        disconnect, which a provider runs by the session id, closed the new
        call's connection and left the ended call's open (RMK-2480)."""
        provider = _IdKeyedProvider()
        backend = _AnsweringBackend()
        bridge = RealtimeAVBridge(provider, backend)
        await asyncio.wait_for(backend.answer(_call()), 1)
        provider.disconnect_gate = asyncio.Event()

        new_call = _call()

        async def end_and_call_again() -> VoiceSession:
            # A hang-up's disconnect runs on a task of its own: the new
            # call's connect begins in the step of the hang-up, before it.
            if ended_by == "caller":
                await backend.simulate_client_disconnected(_call())
            elif ended_by == "backend":
                backend.drop(_call())
                await provider.simulate_audio(_call(), b"\x00\x00")
            return await bridge.connect(new_call)

        ending: list[asyncio.Task[None]] = []
        if ended_by == "application":
            ending.append(asyncio.create_task(bridge.disconnect("call-1")))
            await _loop_turns()
        second = asyncio.create_task(end_and_call_again())
        await _loop_turns()

        assert provider.handshakes == 1
        provider.disconnect_gate.set()
        await asyncio.wait_for(asyncio.gather(second, *ending), 1)
        await backend.simulate_audio_received(_call(), AudioFrame(data=b"\x00\x00"))
        await asyncio.sleep(0)
        await backend.simulate_client_disconnected(new_call)
        await _loop_turns()

        assert provider.audio_to == ["conn2"]
        assert provider.opened == provider.closed == ["conn1", "conn2"]
        await bridge.close()

    async def test_a_hang_up_s_disconnect_that_outlives_the_connect_it_cut_holds_the_next(
        self,
    ) -> None:
        """A caller hangs up while the provider connects their call. The
        hang-up's disconnect of the session is slow: the connect ends, and
        disconnects the session itself, before it. The caller calls again on
        the same session id: the new call connects once the hang-up's
        disconnect has ended, and keeps its connection. Before, it connected
        once the first call's connect had ended, and the hang-up's
        disconnect then closed the new call's connection (RMK-2480)."""
        provider = _IdKeyedProvider()
        backend = _AnsweringBackend()
        bridge = RealtimeAVBridge(provider, backend)
        handshake = provider.hold()
        first = backend.answer(_call())
        await asyncio.wait_for(provider.connecting.wait(), 1)
        hang_up_s_disconnect = provider.hold_disconnect()
        await backend.simulate_client_disconnected(_call())
        handshake.set()
        await asyncio.wait_for(first, 1)
        second = backend.answer(_call())
        await _loop_turns()

        assert provider.handshakes == 1
        hang_up_s_disconnect.set()
        await asyncio.wait_for(second, 1)
        await backend.simulate_audio_received(_call(), AudioFrame(data=b"\x00\x00"))
        await asyncio.sleep(0)

        assert provider.audio_to == ["conn2"]
        assert provider.connections == {"call-1": "conn2"}
        assert provider.leaked() == []
        await bridge.close()

    async def test_a_call_found_gone_ends_once_its_late_hang_up_doing_nothing(self) -> None:
        """The backend forgets a connected call, the provider's audio finds
        its session gone, then the backend reports the hang-up: the call
        ends as its session is found gone, its end reported then, and the
        provider disconnects its session once; the late hang-up does
        nothing. A new call of the session id connects once that disconnect
        has ended. Before, the call stayed registered until its hang-up,
        which reported its end and disconnected the session again
        (RMK-2495)."""
        provider = _IdKeyedProvider()
        backend = _AnsweringBackend()
        ended: list[str] = []
        bridge = RealtimeAVBridge(
            provider, backend, on_call_ended=lambda sid, *_: ended.append(sid)
        )
        call = _call()
        await asyncio.wait_for(backend.answer(call), 1)
        backend.drop(call)
        await provider.simulate_audio(call, b"\x00\x00")
        ended_when_found_gone = list(ended)
        await backend.simulate_client_disconnected(call)
        await asyncio.wait_for(bridge.connect(_call()), 1)

        assert ended_when_found_gone == ended == ["call-1"]
        assert provider.disconnects == 1
        assert provider.connections == {"call-1": "conn2"}
        await bridge.close()

    @pytest.mark.parametrize(
        "first_reported",
        ["the-late-one", "the-late-one-with-another-session", "the-new-call-s-own"],
    )
    async def test_a_late_hang_up_of_a_call_found_gone_leaves_the_next_call_up(
        self, first_reported: str
    ) -> None:
        """A call ends as the provider's audio finds its backend session
        gone, and a new call of its session id connects. The first call's
        late hang-up, reported with a session the new call does not hold,
        leaves the new call up; the new call's own, reported with its
        session, ends it, before the late one too. Once the late one came,
        a hang-up of the id is told by the id alone, as ever. Before, the
        late hang-up ended the new call (RMK-2495)."""
        provider = _IdKeyedProvider()
        backend = _AnsweringBackend()
        ended: list[str] = []
        bridge = RealtimeAVBridge(
            provider, backend, on_call_ended=lambda sid, *_: ended.append(sid)
        )
        first, second = _call(), _call()
        await asyncio.wait_for(backend.answer(first), 1)
        backend.drop(first)
        await provider.simulate_audio(first, b"\x00\x00")
        await asyncio.wait_for(backend.answer(second), 1)
        hang_ups = {
            "the-late-one": [first, _call()],
            "the-late-one-with-another-session": [_call(), second],
            "the-new-call-s-own": [second, first],
        }[first_reported]

        await backend.simulate_client_disconnected(hang_ups[0])
        await _loop_turns()
        after_the_first = dict(provider.connections), list(ended)
        await backend.simulate_client_disconnected(hang_ups[1])
        await _loop_turns()

        up, down = ({"call-1": "conn2"}, ["call-1"]), ({}, ["call-1", "call-1"])
        assert after_the_first == (down if first_reported == "the-new-call-s-own" else up)
        assert (provider.connections, ended) == down
        assert provider.closed == ["conn1", "conn2"]
        await bridge.close()

    @pytest.mark.parametrize("hung_up", ["the-first-call", "the-call-waiting"])
    async def test_a_hang_up_as_a_call_waits_for_one_found_gone_is_told_by_its_session(
        self, hung_up: str
    ) -> None:
        """A call ends as the provider's audio finds its backend session
        gone, and a new call of its session id waits for the provider's
        disconnect of it; then the backend reports a hang-up of the id. The
        first call's, reported with its session, leaves the new call to
        connect once that disconnect has ended; the new call's, reported
        with its own, ends it unconnected. Forgotten with a late hang-up
        told by its id alone, the first call's would end the call waiting
        (RMK-2495)."""
        provider = _IdKeyedProvider()
        backend = _AnsweringBackend()
        bridge = RealtimeAVBridge(provider, backend)
        first, second = _call(), _call()
        await asyncio.wait_for(backend.answer(first), 1)
        held = provider.hold_disconnect()
        backend.drop(first)
        await provider.simulate_audio(first, b"\x00\x00")
        waiting = asyncio.create_task(bridge.connect(second))
        await _loop_turns()

        await backend.simulate_client_disconnected(
            first if hung_up == "the-first-call" else second
        )
        held.set()
        await asyncio.wait_for(waiting, 1)

        connected = {"call-1": "conn2"} if hung_up == "the-first-call" else {}
        assert provider.connections == connected
        await bridge.close()

    async def test_a_hang_up_reported_off_the_loop_s_thread_is_run_on_the_loop(self) -> None:
        """A backend reports a hang-up from a thread of its own: the bridge
        runs it on the loop its calls connect on. The call ends, its end is
        reported, the provider disconnects its session, and a new call of
        the session id connects. Before, it ran on the backend's thread,
        where no loop ran the provider's disconnect: the disconnect was
        lost, its error raised to the backend, the session left open."""
        provider = _IdKeyedProvider()
        backend = _HangsUpOnAThread()
        ended: list[str] = []
        bridge = RealtimeAVBridge(
            provider, backend, on_call_ended=lambda sid, *_: ended.append(sid)
        )
        await asyncio.wait_for(bridge.connect(_call()), 1)

        await backend.hang_up_on_a_thread(_call())
        await _loop_turns()
        await asyncio.wait_for(bridge.connect(_call()), 1)

        assert ended == ["call-1"]
        assert provider.closed == ["conn1"]
        assert provider.connections == {"call-1": "conn2"}
        await bridge.close()
        assert provider.connections == {}

    async def test_a_hang_up_reported_on_a_loop_of_the_backend_s_own_is_run_on_the_bridge_s(
        self,
    ) -> None:
        """A backend reports a hang-up from a thread that runs an event loop
        of its own: the bridge runs it on the loop its calls connect on, and
        a new call of the session id, waiting for the provider's disconnect
        of the ended call, connects once that disconnect has ended. Before,
        the disconnect ran on the backend's loop, and ended there by setting
        the bridge's event from the wrong thread: the waiting connect was
        not woken (under ``-X dev``, the set raised)."""
        let_go = threading.Event()
        provider = _DisconnectsWhenLetGo(let_go)
        backend = _HangsUpOnALoopOfItsOwn()
        bridge = RealtimeAVBridge(provider, backend)
        await asyncio.wait_for(bridge.connect(_call()), 1)
        reporting = asyncio.create_task(backend.hang_up_on_a_loop_of_its_own(_call()))
        await asyncio.to_thread(backend.reported.wait, 1)
        await _loop_turns()

        new_call = asyncio.create_task(bridge.connect(_call()))
        await _loop_turns()
        handshakes_while_it_disconnects = provider.handshakes
        let_go.set()
        try:
            await asyncio.wait_for(new_call, 1)
        finally:
            backend.released.set()
            await asyncio.wait_for(reporting, 3)

        assert handshakes_while_it_disconnects == 1
        assert provider.closed == ["conn1"]
        assert provider.connections == {"call-1": "conn2"}
        await bridge.close()

    def test_a_hang_up_reported_off_the_loop_once_it_closed_ends_nothing(self) -> None:
        """A backend's thread reports a hang-up once the event loop the
        calls connected on has closed, its application ended: the report
        ends nothing and raises nothing to the backend. Before, it was
        handed to the closed loop, which raised ``Event loop is closed`` to
        the backend's thread."""
        provider = _IdKeyedProvider()
        backend = _HangsUpOnAThread()

        async def connect_then_close() -> None:
            bridge = RealtimeAVBridge(provider, backend)
            await bridge.connect(_call())
            await bridge.close()

        asyncio.run(connect_then_close())
        raised: list[BaseException] = []

        def report() -> None:
            try:
                for callback in backend._disconnect_callbacks:
                    callback(_call())
            except BaseException as exc:
                raised.append(exc)

        reporting = threading.Thread(target=report)
        reporting.start()
        reporting.join(1)

        assert raised == []

    async def test_a_session_found_gone_off_the_loop_s_thread_ends_its_call_on_the_loop(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A provider reports audio from a thread of its own, where the
        bridge finds the call's backend session gone: the call ends on the
        loop its calls connect on, once whatever audio follows, its end
        reported and its provider session disconnected; the backend's late
        hang-up then does nothing, and a new call of the session id
        connects. Before, no task could be made on the provider's thread:
        the disconnect was lost, its error raised to the provider, the end
        never reported, and the late hang-up, taken for the gone call's,
        left the session open."""
        caplog.set_level(logging.ERROR, logger="asyncio")
        provider = _IdKeyedProvider()
        backend = _AnsweringBackend()
        ended: list[str] = []
        bridge = RealtimeAVBridge(
            provider, backend, on_call_ended=lambda sid, *_: ended.append(sid)
        )
        call = _call()
        await asyncio.wait_for(backend.answer(call), 1)
        backend.drop(call)

        def report_audio() -> None:
            for _ in range(2):
                for callback in provider._audio_callbacks:
                    callback(call, b"\x00\x00")

        # The loop is busy meanwhile: both reports reach it before it runs
        # either.
        reporting = threading.Thread(target=report_audio)
        reporting.start()
        reporting.join(1)
        await _loop_turns()
        await backend.simulate_client_disconnected(call)
        await asyncio.wait_for(bridge.connect(_call()), 1)

        assert ended == ["call-1"]
        assert provider.disconnects == 1
        assert provider.closed == ["conn1"]
        assert provider.connections == {"call-1": "conn2"}
        assert caplog.records == []
        await bridge.close()

    @pytest.mark.parametrize("stalled", [False, True], ids=["ending", "stalled"])
    async def test_a_cancelled_disconnect_lets_the_provider_s_disconnect_end(
        self, stalled: bool, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """disconnect() cancelled by its caller (a timeout around it) while
        the provider disconnects the call's session: that disconnect runs
        on, still in the session id's turn, a new call of the id waiting for
        it, and the cancellation is raised once it has ended. One that
        outlasts the grace is cut and logged, and frees the id. Before, the
        cancellation cut it at once: the session stayed open until close(),
        and the new call connected beside it (RMK-2493)."""
        monkeypatch.setattr(bridge_module, "_RELEASE_GRACE_S", 0.02 if stalled else 1.0)
        caplog.set_level(logging.WARNING, logger="roomkit.voice.realtime.bridge")
        provider = _IdKeyedProvider()
        bridge = RealtimeAVBridge(provider, MockVoiceBackend())
        await asyncio.wait_for(bridge.connect(_call()), 1)
        gate = provider.hold_disconnect()
        disconnecting = asyncio.create_task(bridge.disconnect("call-1"))
        await _loop_turns()

        disconnecting.cancel()
        new_call = asyncio.create_task(bridge.connect(_call()))
        await _loop_turns()
        handshakes_while_it_disconnects = provider.handshakes
        if not stalled:
            gate.set()
        done, _ = await asyncio.wait({disconnecting}, timeout=1)
        await asyncio.wait_for(new_call, 1)

        assert handshakes_while_it_disconnects == 1
        assert disconnecting in done
        assert disconnecting.cancelled()
        assert provider.closed == ([] if stalled else ["conn1"])
        assert provider.connections == {"call-1": "conn2"}
        assert ("the provider's disconnect outlasted" in caplog.text) is stalled
        await bridge.close()

    @pytest.mark.parametrize("ended_by", ["hang-up", "disconnect()"])
    async def test_a_disconnect_cancelled_before_it_ran_leaves_its_session_id_usable(
        self, ended_by: str
    ) -> None:
        """The task of the provider's disconnect of an ended call, a
        hang-up's or disconnect()'s, is cancelled before its first step, as
        a shutdown cancels every task: a new call of the session id
        connects. Before, the disconnect that never ran stayed counted, and
        the new call's connect waited for it for good."""
        provider = _IdKeyedProvider()
        backend = MockVoiceBackend()
        bridge = RealtimeAVBridge(provider, backend)
        await asyncio.wait_for(bridge.connect(_call()), 1)
        running = asyncio.all_tasks()

        if ended_by == "hang-up":
            await backend.simulate_client_disconnected(_call())
        else:
            # disconnect() makes the task of the provider's disconnect.
            ending = asyncio.create_task(bridge.disconnect("call-1"))
            await asyncio.sleep(0)
        for task in asyncio.all_tasks() - running:
            task.cancel()
        await _loop_turns()
        await asyncio.wait_for(bridge.connect(_call()), 1)

        assert provider.connections == {"call-1": "conn2"}
        if ended_by == "disconnect()":
            assert ending.cancelled()
        await bridge.close()

    async def test_a_connect_during_close_of_a_call_it_has_not_reached_says_closed(self) -> None:
        """close() disconnects its calls one by one: a connect() meanwhile of
        the session id of a call it has not reached yet is refused as the
        bridge is closed, not as the id is in use."""
        provider = _IdKeyedProvider()
        bridge = RealtimeAVBridge(provider, MockVoiceBackend())
        await asyncio.wait_for(bridge.connect(_call("a")), 1)
        await asyncio.wait_for(bridge.connect(_call("b")), 1)
        first_disconnect = provider.hold_disconnect()
        closing = asyncio.create_task(bridge.close())
        await _loop_turns()

        with pytest.raises(RuntimeError, match="RealtimeAVBridge is closed"):
            await bridge.connect(_call("b"))
        first_disconnect.set()
        await asyncio.wait_for(closing, 1)

    async def test_a_close_refuses_at_once_a_connect_waiting_for_a_disconnect(self) -> None:
        """close() refuses a connect() waiting for the provider's disconnect
        of its session id's ended call at once, not once that disconnect
        ends: nothing connects after a close. Before, the connect waited for
        the disconnect, and an answered call's handler with it."""
        provider = _IdKeyedProvider()
        backend = MockVoiceBackend()
        bridge = RealtimeAVBridge(provider, backend)
        await asyncio.wait_for(bridge.connect(_call()), 1)
        hang_up_s_disconnect = provider.hold_disconnect()
        await backend.simulate_client_disconnected(_call())
        waiting = asyncio.create_task(bridge.connect(_call()))
        await _loop_turns()

        await asyncio.wait_for(bridge.close(), 1)
        with pytest.raises(RuntimeError, match="closed"):
            await asyncio.wait_for(waiting, 1)
        hang_up_s_disconnect.set()
        await _loop_turns()

        assert provider.handshakes == 1
        assert provider.connections == {}

    @pytest.mark.parametrize("hung_up", ["while-the-provider-connects", "while-it-waits"])
    async def test_a_call_hung_up_before_it_connected_is_not_handed_to_on_call(
        self, hung_up: str
    ) -> None:
        """``on_call_ended`` has reported the call's end: handed to
        ``on_call`` after it, the call was served as a live one. A call hung
        up while the provider connects it is disconnected once connected; a
        call hung up while it waits for the connect of an earlier call of
        its session id is never connected, its end reported all the same.
        Of two calls hung up as they wait, each hang-up ends its own: the
        second one's does not end the first call again."""
        provider = _IdKeyedProvider()
        backend = _AnsweringBackend()
        handed: list[str] = []
        ended: list[str] = []
        bridge = RealtimeAVBridge(
            provider,
            backend,
            on_call=lambda session: handed.append(session.id),
            on_call_ended=lambda sid, *_: ended.append(sid),
        )
        handshake = provider.hold()
        handlers = [backend.answer(_call())]
        await asyncio.wait_for(provider.connecting.wait(), 1)
        await backend.simulate_client_disconnected(_call())
        if hung_up == "while-it-waits":
            for _ in range(2):
                handlers.append(backend.answer(_call()))
                await _loop_turns()
                await backend.simulate_client_disconnected(_call())

        handshake.set()
        await asyncio.wait_for(asyncio.gather(*handlers), 1)
        await _loop_turns()
        await bridge.close()

        assert handed == []
        assert ended == ["call-1"] * len(handlers)
        assert provider.opened == provider.closed == ["conn1"]

    async def test_a_hung_up_call_refused_hangs_up_no_new_call_of_its_session(self) -> None:
        """A caller hangs up while the provider connects their call, calls
        again on the same session id, then the first call's connect fails.
        The first call is not declined: its caller is gone, and a backend
        hangs up a call by its session id, the new call's too. Before, the
        decline hung up the new call, which then connected all the same:
        handed to ``on_call``, its connection left open with no caller."""
        provider = _IdKeyedProvider(connect_error=ConnectionError("handshake refused"))
        backend = _CallsById()
        handed: list[str] = []
        bridge = RealtimeAVBridge(provider, backend, on_call=lambda s: handed.append(s.id))
        handshake = provider.hold()
        first = backend.answer(_call())
        await asyncio.wait_for(provider.connecting.wait(), 1)
        await backend.caller_hangs_up(_call())
        second = backend.answer(_call())
        await _loop_turns()

        handshake.set()
        await asyncio.wait_for(asyncio.gather(first, second), 1)

        assert backend.hung_up_by_the_bridge == []
        assert backend.live == {"call-1": 2}
        assert handed == ["call-1"]
        assert provider.connections == {"call-1": "conn2"}
        await bridge.close()

    @pytest.mark.parametrize("before", ["nothing", "a-call-found-gone"])
    async def test_a_call_hung_up_as_its_failed_connect_rolls_back_is_not_declined(
        self, before: str
    ) -> None:
        """A caller's handshake fails and, while the bridge rolls the
        connect back (the provider's disconnect of the unconnected session),
        the caller hangs up and calls again on the same session id. The
        first call is not declined: a decline would hang up the new call.
        Its end is not reported, as for any call whose connect rolls back.
        Before, the hang-up found no call of its id, the first call was
        declined, and the new call, hung up by it, connected all the same:
        handed to ``on_call``, its connection left open.

        The same after an earlier call of the id ended as its backend
        session was found gone, its late hang-up still awaited: the hang-up
        is the rolling-back call's own, and the late one, when it comes,
        leaves the new call up. Before, the hang-up was taken for that late
        one, and the late one then ended the new call (RMK-2495)."""
        provider = _IdKeyedProvider(connect_error=ConnectionError("handshake refused"))
        backend = _CallsById()
        handed: list[str] = []
        ended: list[str] = []
        bridge = RealtimeAVBridge(
            provider,
            backend,
            on_call=lambda session: handed.append(session.id),
            on_call_ended=lambda sid, *_: ended.append(sid),
        )
        gone = _call()
        earlier = int(before == "a-call-found-gone")
        if earlier:
            await asyncio.wait_for(backend.answer(gone), 1)
            backend.drop(gone)
            await provider.simulate_audio(gone, b"\x00\x00")
            await _loop_turns()
            provider.connecting.clear()
        handshake = provider.hold()
        failing = _call()
        first = backend.answer(failing)
        await asyncio.wait_for(provider.connecting.wait(), 1)
        rollback = provider.disconnect_gate = asyncio.Event()
        handshake.set()
        await _loop_turns()
        await backend.caller_hangs_up(failing)
        second = backend.answer(_call())
        await _loop_turns()

        rollback.set()
        await asyncio.wait_for(asyncio.gather(first, second), 1)
        if earlier:
            await backend.simulate_client_disconnected(gone)
            await _loop_turns()

        assert backend.hung_up_by_the_bridge == []
        assert backend.live == {"call-1": 2 + earlier}
        assert handed == ["call-1"] * (1 + earlier)
        assert ended == ["call-1"] * earlier
        assert provider.connections == {"call-1": f"conn{2 + earlier}"}
        await bridge.close()

    async def test_a_hang_up_as_a_failed_connect_rolls_back_ends_the_call_waiting(
        self,
    ) -> None:
        """A connect()'s handshake fails and, while the bridge rolls it
        back, a new call of its session id connects, then the session hangs
        up. The hang-up is the waiting call's, as a call waits only once its
        session's earlier call has ended: it is never connected, and its end
        is reported. Before, the first call, out of the calls as it rolled
        back, took the hang-up, and the waiting call connected to a session
        gone, its end never reported."""
        provider = _IdKeyedProvider(connect_error=ConnectionError("handshake refused"))
        backend = MockVoiceBackend()
        ended: list[str] = []
        bridge = RealtimeAVBridge(
            provider, backend, on_call_ended=lambda sid, *_: ended.append(sid)
        )
        handshake = provider.hold()
        first = asyncio.create_task(bridge.connect(_call()))
        await asyncio.wait_for(provider.connecting.wait(), 1)
        rollback = provider.disconnect_gate = asyncio.Event()
        handshake.set()
        await _loop_turns()
        waiting = asyncio.create_task(bridge.connect(_call()))
        await _loop_turns()
        await backend.simulate_client_disconnected(_call())
        rollback.set()

        with pytest.raises(ConnectionError, match="handshake refused"):
            await asyncio.wait_for(first, 1)
        await asyncio.wait_for(waiting, 1)

        assert ended == ["call-1"]
        assert provider.handshakes == 1
        assert provider.connections == {}
        assert provider.leaked() == []
        await bridge.close()

    async def test_a_connect_cancelled_while_it_waits_connects_nothing(self) -> None:
        """Cancelled while it waits for the connect under way on its session
        id, a connect() ends cancelled without waiting further: it connects
        nothing, and the next call of that id connects once the connect
        under way has ended, as it would have."""
        provider = _IdKeyedProvider()
        backend = MockVoiceBackend()
        bridge = RealtimeAVBridge(provider, backend)
        handshake = provider.hold()
        first = asyncio.create_task(bridge.connect(_call()))
        await asyncio.wait_for(provider.connecting.wait(), 1)
        await backend.simulate_client_disconnected(_call())
        waiting = asyncio.create_task(bridge.connect(_call()))
        await _loop_turns()

        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(waiting, 1)
        third = asyncio.create_task(bridge.connect(_call()))
        await _loop_turns()
        handshake.set()
        await asyncio.wait_for(asyncio.gather(first, third), 1)

        assert provider.handshakes == 2
        assert provider.most_at_once == 1
        assert provider.connections == {"call-1": "conn2"}
        assert provider.leaked() == []
        await bridge.close()

    async def test_a_close_while_a_connect_waits_refuses_it(self) -> None:
        """close() does not wait for a connect() waiting on its session id.
        That connect() raises once the connect it waits for has ended, and
        never connects the provider."""
        provider = _IdKeyedProvider()
        backend = MockVoiceBackend()
        bridge = RealtimeAVBridge(provider, backend)
        handshake = provider.hold()
        first = asyncio.create_task(bridge.connect(_call()))
        await asyncio.wait_for(provider.connecting.wait(), 1)
        await backend.simulate_client_disconnected(_call())
        waiting = asyncio.create_task(bridge.connect(_call()))
        await _loop_turns()

        await asyncio.wait_for(bridge.close(), 1)
        handshake.set()
        results = await asyncio.wait_for(asyncio.gather(first, waiting, return_exceptions=True), 1)

        assert [type(result) for result in results] == [RuntimeError, RuntimeError]
        assert all("closed" in str(result) for result in results)
        assert provider.handshakes == 1
        assert provider.connections == {}
        assert provider.leaked() == []

    async def test_a_connect_under_way_holds_up_no_other_session(self) -> None:
        """Only the connects of one session id wait for each other."""
        provider = _IdKeyedProvider()
        bridge = RealtimeAVBridge(provider, MockVoiceBackend())
        handshake = provider.hold()
        first = asyncio.create_task(bridge.connect(_call("call-1")))
        await asyncio.wait_for(provider.connecting.wait(), 1)

        await asyncio.wait_for(bridge.connect(_call("call-2")), 1)
        assert not first.done()
        handshake.set()
        await asyncio.wait_for(first, 1)

        assert provider.connections == {"call-1": "conn1", "call-2": "conn2"}
        await bridge.close()


class TestRealtimeAVBridgeSessionInUse:
    """A connect() of a session id whose call is connected or connecting is
    refused, as SIP's backend refuses an INVITE for a session id in use
    (RMK-2479). A provider keys a session by its id: the second connect
    took the call's place, and the connection it replaced was left open."""

    async def test_a_connect_of_a_session_whose_call_is_up_is_refused(self) -> None:
        """connect() called three times on one session id: the first call
        connects, the next two are refused, and the call is left as it was:
        one handshake, its audio reaching its connection, its hang-up
        closing it and reported once. A connect of the id after that
        hang-up connects. Before, each connect returned and took the call's
        place: three handshakes, the first two connections left open."""
        provider = _IdKeyedProvider()
        backend = MockVoiceBackend()
        ended: list[str] = []
        bridge = RealtimeAVBridge(
            provider, backend, on_call_ended=lambda sid, *_: ended.append(sid)
        )
        await asyncio.wait_for(bridge.connect(_call()), 1)

        for _ in range(2):
            with pytest.raises(RuntimeError, match="session id 'call-1' is in use") as refused:
                await asyncio.wait_for(bridge.connect(_call()), 1)
            # The providers' refusal, which is a ValueError too (RMK-2501).
            assert isinstance(refused.value, ValueError)
        await backend.simulate_audio_received(_call(), AudioFrame(data=b"\x00\x00"))
        await asyncio.sleep(0)
        await backend.simulate_client_disconnected(_call())
        await _loop_turns()

        assert provider.handshakes == 1
        assert provider.audio_to == ["conn1"]
        assert provider.closed == ["conn1"]
        assert ended == ["call-1"]
        await asyncio.wait_for(bridge.connect(_call()), 1)
        assert provider.connections == {"call-1": "conn2"}
        assert provider.leaked() == []
        await bridge.close()

    @pytest.mark.parametrize("connecting", ["handshaking", "waiting"])
    async def test_a_connect_of_a_session_whose_call_connects_is_refused(
        self, connecting: str
    ) -> None:
        """A connect() of a session id whose call still connects is refused
        at once: the provider's handshake under way, or the call waiting for
        the provider's disconnect of the id's ended call (RMK-2480). The
        connecting call then connects, and keeps its connection. Before, the
        refused connect waited for the id's turn, then connected and took
        the call's place, the call's connection left open."""
        provider = _IdKeyedProvider()
        backend = MockVoiceBackend()
        bridge = RealtimeAVBridge(provider, backend)
        if connecting == "handshaking":
            opened = provider.hold()
            call = asyncio.create_task(bridge.connect(_call()))
            await asyncio.wait_for(provider.connecting.wait(), 1)
        else:
            await asyncio.wait_for(bridge.connect(_call()), 1)
            opened = provider.hold_disconnect()
            await backend.simulate_client_disconnected(_call())
            await _loop_turns()
            call = asyncio.create_task(bridge.connect(_call()))
            await _loop_turns()

        with pytest.raises(RuntimeError, match="session id 'call-1' is in use"):
            await asyncio.wait_for(bridge.connect(_call()), 1)
        opened.set()
        await asyncio.wait_for(call, 1)
        await backend.simulate_audio_received(_call(), AudioFrame(data=b"\x00\x00"))
        await asyncio.sleep(0)

        connected = "conn1" if connecting == "handshaking" else "conn2"
        assert provider.audio_to == [connected]
        assert provider.connections == {"call-1": connected}
        assert provider.leaked() == []
        await bridge.close()

    async def test_a_connect_as_the_one_under_way_ends_is_refused_while_the_call_it_woke_waits(
        self,
    ) -> None:
        """A caller hangs up while the provider connects their call, then
        calls twice on the same session id: the first new call hangs up as
        it waits, which frees the id, and the second waits behind it. A
        connect() of the id begun in the step where the hung-up call's
        connect ends, before the calls it woke have run, is refused: the
        id's turn stays while a woken call has not taken it. The second new
        call then connects, and keeps its connection. Before, that connect
        waited for the woken calls, then connected and took the second new
        call's place."""
        provider = _IdKeyedProvider()
        backend = MockVoiceBackend()
        bridge = RealtimeAVBridge(provider, backend)
        handshake = provider.hold()
        first = asyncio.create_task(bridge.connect(_call()))
        await asyncio.wait_for(provider.connecting.wait(), 1)
        await backend.simulate_client_disconnected(_call())
        await _loop_turns()
        hung_up = asyncio.create_task(bridge.connect(_call()))
        await _loop_turns()
        await backend.simulate_client_disconnected(_call())
        call = asyncio.create_task(bridge.connect(_call()))
        await _loop_turns()

        async def connect_as_the_first_ends() -> VoiceSession:
            # Woken as the first connect ends, after the call it woke.
            await first
            return await bridge.connect(_call())

        again = asyncio.create_task(connect_as_the_first_ends())
        await _loop_turns()
        handshake.set()
        with pytest.raises(RuntimeError, match="session id 'call-1' is in use"):
            await asyncio.wait_for(again, 1)
        await asyncio.wait_for(asyncio.gather(hung_up, call), 1)

        assert provider.handshakes == 2
        assert provider.connections == {"call-1": "conn2"}
        assert provider.leaked() == []
        await bridge.close()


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


class _AnsweringBackend(MockVoiceBackend):
    """A backend that answers a call, then hands it to its ``on_call``
    callback as SIP's backend does: on a task of its own, whose error the
    backend logs as SIP's logs it. With *hang_up_error*, disconnect()
    raises it once it has recorded the call."""

    def __init__(self, *, hang_up_error: Exception | None = None) -> None:
        super().__init__()
        self._on_call: Callable[[VoiceSession], Any] | None = None
        self._hang_up_error = hang_up_error

    def on_call(self, callback: Callable[[VoiceSession], Any]) -> None:
        self._on_call = callback

    def answer(self, session: VoiceSession) -> asyncio.Task[Any]:
        assert self._on_call is not None
        self._sessions[session.id] = session
        task = asyncio.get_running_loop().create_task(self._on_call(session))
        task.add_done_callback(log_fire_and_forget_exception)
        return task

    def drop(self, session: VoiceSession) -> None:
        """Forget the call, as SIP's backend can before it reports the
        hang-up: ``get_session()`` no longer finds it."""
        del self._sessions[session.id]

    async def disconnect(self, session: VoiceSession) -> None:
        await super().disconnect(session)
        if self._hang_up_error is not None:
            raise self._hang_up_error


class _HangsUpOnAThread(MockVoiceBackend):
    """A backend that reports a hang-up from a thread of its own, as a SIP
    or WebRTC stack's callback thread does: off the event loop's thread."""

    async def hang_up_on_a_thread(self, session: VoiceSession) -> None:
        def report() -> None:
            for callback in self._disconnect_callbacks:
                callback(session)

        await asyncio.to_thread(report)


class _HangsUpOnALoopOfItsOwn(MockVoiceBackend):
    """A backend that reports a hang-up from a thread running an event loop
    of its own, which runs the tasks made on it, then goes on running, as a
    backend's does, until ``released``: its end wakes no other loop."""

    def __init__(self) -> None:
        super().__init__()
        self.reported = threading.Event()
        self.released = threading.Event()

    async def hang_up_on_a_loop_of_its_own(self, session: VoiceSession) -> None:
        async def report() -> None:
            for callback in self._disconnect_callbacks:
                callback(session)
            self.reported.set()
            others = asyncio.all_tasks() - {asyncio.current_task()}
            await asyncio.gather(*others, return_exceptions=True)
            self.released.wait(2)

        await asyncio.to_thread(asyncio.run, report())


class _DisconnectsWhenLetGo(_IdKeyedProvider):
    """A provider whose disconnect ends once *let_go*, a thread's event, is
    set, on whichever loop runs it."""

    def __init__(self, let_go: threading.Event) -> None:
        super().__init__()
        self._let_go = let_go

    async def disconnect(self, session: VoiceSession) -> None:
        while not self._let_go.is_set():
            await asyncio.sleep(0.001)
        await super().disconnect(session)


class _CallsById(_AnsweringBackend):
    """An answering backend that finds a call by its session id, as SIP's
    finds its dialog: disconnect() hangs up the live call of that id,
    which ``hung_up_by_the_bridge`` records by its number, the first call
    answered 1."""

    def __init__(self) -> None:
        super().__init__()
        self.live: dict[str, int] = {}
        self.hung_up_by_the_bridge: list[int] = []
        self._answered = 0

    def answer(self, session: VoiceSession) -> asyncio.Task[Any]:
        self._answered += 1
        self.live[session.id] = self._answered
        return super().answer(session)

    async def caller_hangs_up(self, session: VoiceSession) -> None:
        self.live.pop(session.id, None)
        await self.simulate_client_disconnected(session)

    async def disconnect(self, session: VoiceSession) -> None:
        call = self.live.pop(session.id, None)
        if call is not None:
            self.hung_up_by_the_bridge.append(call)
        await super().disconnect(session)


class TestRealtimeAVBridgeIncomingCall:
    """A call the backend answered, handed to the bridge's handler."""

    @pytest.mark.parametrize(
        ("refusal", "hang_up_fails"),
        [("closed", False), ("connect-fails", False), ("closed", True)],
        ids=["closed", "connect-fails", "closed-hang-up-fails"],
    )
    async def test_a_call_the_bridge_refuses_is_hung_up(
        self, refusal: str, hang_up_fails: bool, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A call answered after close(), or whose connect fails, is
        declined: hung up, logged at INFO, never handed to ``on_call``.
        Left up, its caller heard silence, and the backend logged an
        ERROR. A failed hang-up is logged as a warning. The caller's number
        is in none of those records."""
        caplog.set_level(logging.INFO)
        provider = _GatedProvider(
            connect_error=ConnectionError("handshake refused")
            if refusal == "connect-fails"
            else None
        )
        backend = _AnsweringBackend(
            hang_up_error=ConnectionError("no dialog") if hang_up_fails else None
        )
        handed: list[str] = []
        bridge = RealtimeAVBridge(provider, backend, on_call=lambda s: handed.append(s.id))
        if refusal == "closed":
            await bridge.close()

        await asyncio.wait_for(backend.answer(_call_from_a_number()), 1)
        await bridge.close()

        assert [c.args["session_id"] for c in backend.calls if c.method == "disconnect"] == [
            "call-1"
        ]
        assert _CALLER not in caplog.text
        assert handed == []
        declined = [r for r in caplog.records if "declined the call" in r.getMessage()]
        assert [r.levelno for r in declined] == [logging.INFO]
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
        failed_hang_up = "hanging up the declined call" in caplog.text
        assert failed_hang_up is hang_up_fails

    async def test_a_call_the_bridge_connects_is_handed_to_on_call(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A call the bridge connects is handed to ``on_call`` and stays up;
        its INFO records name the call, not its caller's number."""
        caplog.set_level(logging.INFO)
        backend = _AnsweringBackend()
        handed: list[str] = []
        bridge = RealtimeAVBridge(_GatedProvider(), backend, on_call=lambda s: handed.append(s.id))

        await asyncio.wait_for(backend.answer(_call_from_a_number()), 1)

        assert handed == ["call-1"]
        assert not [c for c in backend.calls if c.method == "disconnect"]
        await bridge.close()
        connected = [r.getMessage() for r in caplog.records if "Bridge connected" in r.msg]
        assert len(connected) == 1
        assert _CALLER not in caplog.text

    async def test_a_handler_cancelled_while_the_call_connects_hangs_nothing_up(self) -> None:
        """A cancellation of the handler is no refusal: it propagates,
        nothing is hung up, and the provider's session, open from the start
        of its connect, is closed."""
        provider = _GatedProvider(opening_first=True)
        provider.gate.clear()
        backend = _AnsweringBackend()
        bridge = RealtimeAVBridge(provider, backend)
        handler = backend.answer(_call())
        await asyncio.wait_for(provider.connecting.wait(), 1)

        handler.cancel()
        with pytest.raises(asyncio.CancelledError):
            await handler

        assert not [c for c in backend.calls if c.method == "disconnect"]
        assert provider.open_sessions == set()
        await bridge.close()

    async def test_an_on_call_that_raises_leaves_the_call_up(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """An error of ``on_call`` is the application's, no refusal: the
        backend logs it as an ERROR, nothing is hung up, and the call stays
        connected to the provider."""
        caplog.set_level(logging.INFO)
        provider = _GatedProvider()
        backend = _AnsweringBackend()

        def on_call(session: VoiceSession) -> None:
            raise KeyError("no route for the call")

        bridge = RealtimeAVBridge(provider, backend, on_call=on_call)

        with pytest.raises(KeyError):
            await asyncio.wait_for(backend.answer(_call()), 1)

        assert not [c for c in backend.calls if c.method == "disconnect"]
        assert provider.open_sessions == {"call-1"}
        logged = [r.levelno for r in caplog.records if "no route for the call" in r.getMessage()]
        assert logged == [logging.ERROR]
        assert "declined the call" not in caplog.text
        await bridge.close()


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


async def test_bridge_sends_encoded_video_through_the_public_call_track() -> None:
    from tests.test_av_channel import _CallsWithVideo, _NalEncoder

    backend = _CallsWithVideo()
    provider = MockRealtimeAudioVideoProvider()
    bridge = RealtimeAVBridge(provider, backend, encoder=_NalEncoder([b"g", b"e"]))
    try:
        call = await backend.connect("room", "alice", "phone")
        session = await bridge.connect(call)
        await provider.simulate_video(session, _frame())
        assert await asyncio.to_thread(backend.video.first_sent.wait, 1)
        [(sid, frame)] = backend.video.sent
        assert sid == call.id
        assert frame.data == b"\x00\x00\x00\x01g\x00\x00\x00\x01e"
        assert frame.keyframe
        assert backend.video.threads == [threading.get_ident()]
    finally:
        await bridge.close()


async def test_each_call_in_turn_sees_an_avatar_frame_once() -> None:
    provider, avatar = MockRealtimeProvider(), _GatedAvatar()
    bridge = RealtimeAVBridge(provider, MockVoiceBackend(), avatar=avatar)
    seen: list[str] = []
    bridge.add_video_tap(lambda session, frame: seen.append(session.id))
    try:
        for session_id in ("first", "second"):
            await bridge.connect(_call(session_id))
            avatar.show(_frame())
            await bridge.disconnect(session_id)
        assert seen == ["first", "second"]
    finally:
        await bridge.close()


async def test_bridge_async_avatar_frames_never_reach_another_call() -> None:
    from tests.test_av_channel import _CallbackAvatar, _CallsWithVideo

    backend = _CallsWithVideo()
    avatar = _CallbackAvatar()
    provider = MockRealtimeProvider()
    bridge = RealtimeAVBridge(provider, backend, avatar=avatar, provider_sample_rate=16000)
    seen: list[str] = []
    bridge.add_video_tap(lambda session, frame: seen.append(session.id))
    try:
        first = await bridge.connect(await backend.connect("one", "alice", "phone"))
        other = await bridge.connect(await backend.connect("two", "bob", "phone"))
        await provider.simulate_audio(first, b"aa")
        await provider.simulate_audio(other, b"bb")
        avatar.show(_frame())
        await bridge.disconnect(first.id)
        avatar.show(_frame())
        assert seen == [first.id]
        assert avatar.fed == [b"aa"]
    finally:
        await bridge.close()


class _CloudAvatar(_GatedAvatar):
    """An asynchronous avatar: its frames come through ``on_video`` alone."""

    @property
    def is_async(self) -> bool:
        return True

    def feed_audio(self, pcm_data: bytes, sample_rate: int = 16000) -> list[VideoFrame]:
        return []


def _seen_by(bridge: RealtimeAVBridge) -> list[str]:
    """The session id of each call a frame is shown on, as they come."""
    seen: list[str] = []
    bridge.add_video_tap(lambda session, frame: seen.append(session.id))
    return seen


def _without_avatar(caplog: pytest.LogCaptureFixture) -> int:
    """How many times the bridge logged that a call goes without its avatar."""
    return sum("goes without the avatar" in record.getMessage() for record in caplog.records)


async def test_an_audio_only_call_leaves_the_avatar_to_the_video_calls(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from tests.test_av_channel import _CallsWithVideo

    backend = _CallsWithVideo(without_video=frozenset({"alice"}))
    provider, avatar = MockRealtimeProvider(), _CloudAvatar()
    bridge = RealtimeAVBridge(provider, backend, avatar=avatar)
    seen = _seen_by(bridge)
    try:
        await bridge.connect(await backend.connect("r", "alice", "phone"))
        assert avatar.starts == 0
        bob = await bridge.connect(await backend.connect("r", "bob", "phone"))
        avatar.show(_frame())
        assert _without_avatar(caplog) == 0
        await bridge.disconnect(bob.id)
        await bridge.connect(await backend.connect("r", "carol", "phone"))
        avatar.show(_frame())
        assert seen == [bob.id]
        assert _without_avatar(caplog) == 1
    finally:
        await bridge.close()
    assert not avatar.session_open


async def test_over_a_backend_without_video_the_avatar_shows_on_the_taps() -> None:
    avatar = _CloudAvatar()
    bridge = RealtimeAVBridge(MockRealtimeProvider(), MockVoiceBackend(), avatar=avatar)
    try:
        call = await bridge.connect(_call())
        seen = _seen_by(bridge)  # a tap may come once the call is up
        avatar.show(_frame())
        assert seen == [call.id]
    finally:
        await bridge.close()


@pytest.mark.parametrize("failure", ["avatar", "provider", "hang-up"])
@pytest.mark.parametrize("another", [True, False])
async def test_a_call_that_never_connected_gives_its_avatar_back(
    failure: str, another: bool
) -> None:
    """The next call gets it; with no other, close() still stops it."""
    provider = _GatedProvider(connect_error=ConnectionError() if failure == "provider" else None)
    backend = MockVoiceBackend()
    avatar = _CloudAvatar(failing=failure == "avatar")
    bridge = RealtimeAVBridge(provider, backend, avatar=avatar)
    seen = _seen_by(bridge)
    if failure == "hang-up":
        provider.gate.clear()
        connecting = asyncio.create_task(bridge.connect(_call("first")))
        await provider.connecting.wait()
        await backend.simulate_client_disconnected(_call("first"))
        provider.gate.set()
        await asyncio.gather(connecting, return_exceptions=True)
    else:
        with pytest.raises(ConnectionError):
            await bridge.connect(_call("first"))
    try:
        provider._connect_error = None
        avatar.show(_frame())
        if another:
            await bridge.connect(_call("second"))
            avatar.show(_frame())
            assert seen == ["second"]
    finally:
        await bridge.close()
    assert not avatar.session_open


async def test_an_avatar_a_failed_call_spoke_to_shows_on_no_other() -> None:
    """Its frames of what that call said may still come."""
    provider = _GatedProvider(connect_error=ConnectionError("refused"))
    provider.gate.clear()
    backend, avatar = MockVoiceBackend(), _CloudAvatar()
    bridge = RealtimeAVBridge(provider, backend, avatar=avatar)
    seen = _seen_by(bridge)
    try:
        call = await backend.connect("r", "alice", "phone")
        connecting = asyncio.create_task(bridge.connect(call))
        await provider.connecting.wait()
        await provider.simulate_audio(call, b"\x01\x00" * 160)
        provider.gate.set()
        with pytest.raises(ConnectionError):
            await connecting
        provider._connect_error = None
        await bridge.connect(await backend.connect("r", "bob", "phone"))
        avatar.show(_frame())
        assert seen == []
    finally:
        await bridge.close()


class _FlushingProvider(_GatedProvider):
    """Hands over the caller's last words as it disconnects, as a provider
    whose transcript is final once its session ends."""

    async def disconnect(self, session: VoiceSession) -> None:
        await super().disconnect(session)
        await self.simulate_transcription(session, "call me back", "user")


@pytest.mark.parametrize("ended_by", ["hang-up", "disconnect", "close"])
async def test_the_last_words_of_a_call_are_transcribed(ended_by: str) -> None:
    provider, backend = _FlushingProvider(), MockVoiceBackend()
    heard: list[str] = []
    bridge = RealtimeAVBridge(
        provider, backend, on_transcription=lambda role, text, final: heard.append(text)
    )
    try:
        call = _call()
        first = await bridge.connect(call)
        gate = provider.disconnect_gate = asyncio.Event()
        ending = None
        if ended_by == "hang-up":
            await backend.simulate_client_disconnected(call)
        else:
            end = bridge.disconnect(call.id) if ended_by == "disconnect" else bridge.close()
            ending = asyncio.create_task(end)
        await asyncio.wait_for(provider.disconnecting.wait(), 1)
        await provider.simulate_transcription(_call(), "of no call", "user")
        assert heard == []
        gate.set()
        if ending is not None:
            await ending
        if ended_by != "close":
            # The next call of the id connects once the disconnect has ended.
            second = await bridge.connect(_call())
            await provider.simulate_transcription(first, "too late", "user")
            await provider.simulate_transcription(second, "hello", "user")
        assert heard == ["call me back", "hello"][: 1 + (ended_by != "close")]
    finally:
        provider.disconnect_gate = None
        await bridge.close()


async def test_bridge_discards_old_audio_and_video_when_an_id_is_reused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.test_av_channel import _CallsWithVideo, _NalEncoder

    backend = _CallsWithVideo(without_video=frozenset({"bob"}))
    monkeypatch.setattr("roomkit.voice.backends.mock.uuid4", lambda: MagicMock(hex="reused"))
    provider = MockRealtimeAudioVideoProvider()
    bridge = RealtimeAVBridge(provider, backend, encoder=_NalEncoder([b"e"]))
    try:
        first = await backend.connect("a", "alice", "phone")
        previous = await bridge.connect(first)
        await bridge.disconnect(first.id)
        await backend.disconnect(first)
        call = await backend.connect("b", "bob", "phone")
        current = await bridge.connect(call)
        await provider.simulate_audio(previous, b"\x01\x00" * 3)
        await provider.simulate_video(current, _frame())
        # The single encode worker and the loop have now processed the old frame.
        assert bridge._encode_pool is not None
        await asyncio.wrap_future(bridge._encode_pool.submit(lambda: None))
        assert not backend.sent_audio
        assert not backend.video.sent
    finally:
        await bridge.close()


async def test_bridge_resets_a_buffering_encoder_between_calls() -> None:
    from tests.test_av_channel import _CallsWithVideo, _NalEncoder

    class Delayed(_NalEncoder):
        def encode(self, frame: VideoFrame) -> list[bytes]:
            prior, self.nals = self.nals, [bytes([frame.sequence])]
            return prior

        def reset(self) -> None:
            self.nals.clear()

    backend = _CallsWithVideo()
    provider = MockRealtimeAudioVideoProvider()
    bridge = RealtimeAVBridge(provider, backend, encoder=Delayed([]))
    try:
        a = await bridge.connect(await backend.connect("a", "alice", "phone"))
        b = await bridge.connect(await backend.connect("b", "bob", "phone"))
        for seq, peer in enumerate((a, b, b), 1):
            await provider.simulate_video(peer, VideoFrame(data=b"test", sequence=seq))
        assert await asyncio.to_thread(backend.video.first_sent.wait, 1)
        assert backend.video.sent[0][1].data == b"\x02"
    finally:
        await bridge.close()


async def test_bridge_advertises_the_transport_rate_for_raw_pcm() -> None:
    backend = MockVoiceBackend()
    provider = MockRealtimeProvider()
    bridge = RealtimeAVBridge(provider, backend)
    try:
        call = await backend.connect(
            "a", "alice", "phone", metadata={"transport_sample_rate": 8000}
        )
        peer = await bridge.connect(call)
        request = next(c for c in provider.calls if c.method == "connect")
        assert request.args["input_sample_rate"] == 8000
        bridge._on_backend_audio(call, b"\x00\x00")
        await _loop_turns()
        assert peer.metadata["_input_rate"] == 8000
        await backend.simulate_audio_received(
            call, AudioFrame(data=b"\x00\x00", sample_rate=24000)
        )
        await _loop_turns()
        assert peer.metadata["_input_rate"] == 24000
    finally:
        await bridge.close()


async def test_same_caller_cannot_receive_pcm_from_a_replaced_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.test_av_channel import _CallsWithVideo

    backend = _CallsWithVideo()
    monkeypatch.setattr("roomkit.voice.backends.mock.uuid4", lambda: MagicMock(hex="reused"))
    provider = MockRealtimeAudioVideoProvider()
    bridge = RealtimeAVBridge(provider, backend)
    try:
        first = await backend.connect("a", "alice", "phone")
        await bridge.connect(first)
        await bridge.disconnect(first.id)
        await backend.disconnect(first)
        second = await backend.connect("a", "alice", "phone")
        peer = await bridge.connect(second)
        await backend.simulate_client_disconnected(first)
        await _loop_turns()
        await backend.simulate_audio_received(first, AudioFrame(data=b"old!"))
        await backend.simulate_audio_received(second, AudioFrame(data=b"new!"))
        await _loop_turns()
        assert [pcm for _, pcm in provider.sent_audio] == [b"new!"]

        # A new backend call can predate the old call's disconnect callback.
        await backend.connect("a", "alice", "phone")
        await provider.simulate_audio(peer, b"leak")
        await _loop_turns()
        assert not backend.sent_audio
    finally:
        await bridge.close()
