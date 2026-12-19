"""Generic bridge between a RealtimeAudioVideoProvider and a voice/video backend.

Wires bidirectional audio and outbound avatar video between any
:class:`RealtimeAudioVideoProvider` and any :class:`VoiceBackend`,
with optional video encoding for an :class:`AudioVideoBackend`'s calls.
The bridge follows the call: the backend's ``on_client_disconnected``
ends it, with or without video.

Audio path:
    Backend audio in → ``provider.send_audio()``
    Provider audio out → resample → ``backend.send_audio()``

Video path (with encoder):
    Provider video out → ``VideoEncoderProvider.encode()`` → backend RTP

Video path (passthrough / no encoder):
    Provider video out → video taps only (display, recording)

Requirements for video encoding:
    pip install roomkit[video]   # PyAV + numpy
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import inspect
import logging
import math
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from weakref import WeakValueDictionary

from roomkit.core.task_utils import cancel_and_wait, log_task_exception
from roomkit.telemetry.redaction import redact
from roomkit.video._annexb import access_unit
from roomkit.video.backends.av import AudioVideoBackend, _video_for_call
from roomkit.video.pipeline.engine import VideoPipeline
from roomkit.voice.backends.base import VoiceBackend
from roomkit.voice.base import VoiceSession, VoiceSessionState
from roomkit.voice.realtime.provider import (
    RealtimeAudioVideoProvider,
    RealtimeVoiceProvider,
    _SessionIdInUseError,
)

if TYPE_CHECKING:
    from roomkit.video.avatar.base import AvatarProvider
    from roomkit.video.base import VideoSession
    from roomkit.video.events import VideoDetectionEvent
    from roomkit.video.pipeline.config import VideoPipelineConfig
    from roomkit.video.pipeline.encoder.base import VideoEncoderProvider
    from roomkit.video.video_frame import VideoFrame

logger = logging.getLogger("roomkit.voice.realtime.bridge")

# Lazy-loaded numpy
_np: Any = None


def _get_np() -> Any:
    global _np
    if _np is None:
        import numpy as np

        _np = np
    return _np


# ---------------------------------------------------------------------------
# Audio resampler (provider rate → backend codec rate)
# ---------------------------------------------------------------------------


def resample_pcm(pcm: bytes, from_rate: int, to_rate: int) -> bytes:
    """Resample int16 PCM via linear interpolation.

    Args:
        pcm: Input PCM int16 LE bytes.
        from_rate: Source sample rate (Hz).
        to_rate: Target sample rate (Hz).

    Returns:
        Resampled PCM int16 LE bytes.
    """
    if from_rate == to_rate:
        return pcm
    np = _get_np()
    src = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    n_out = int(len(src) * to_rate / from_rate)
    if n_out == 0:
        return b""
    x_old = np.linspace(0, 1, len(src))
    x_new = np.linspace(0, 1, n_out)
    resampled = np.interp(x_new, x_old, src)
    result: bytes = resampled.astype(np.int16).tobytes()
    return result


# ---------------------------------------------------------------------------
# Per-call state
# ---------------------------------------------------------------------------


# The key the shared avatar's frames go through the video pipeline under.
_AVATAR = "avatar"
# What the logs call the avatar's stop and the provider's disconnect.
_AVATAR_STOP = "the avatar's stop"
_PROVIDER_DISCONNECT = "the provider's disconnect"

# How long a cancelled task still waits for a release under way, the avatar's
# stop or the provider's disconnect of a call that did not connect or hung up
# as it connected: cut midway, a release leaves a paid session open. One that
# stalls past it is cut, so that no close hangs behind it. 5 s is the longest
# single wait a built-in provider gives its close (Anam realtime's
# CLOSE_TIMEOUT_S, ElevenLabs realtime's wait for its session's end); the Anam
# avatar's stop has no bound of its own. A close that chains several waits, as
# OpenAI Live's does (5 s for session.closed, then up to 4 s for its socket),
# can be cut in its last one (RMK-2438).
_RELEASE_GRACE_S = 5.0


@dataclass(eq=False)
class _CallState:
    backend_session: VoiceSession
    provider_session: VoiceSession
    video_track: VideoSession | None = None
    input_rate: int = 16000
    tracked: bool = False
    frame_count: int = 0
    audio_out_count: int = 0
    frame_seq: int = 0
    connected: bool = False
    closed: bool = False
    encoder_key: object = field(default_factory=object)


@dataclass
class _ConnectTurn:
    """The connects of one session id, which run one at a time: the lock
    the connect under way holds, the call that connect is for, the calls
    waiting for it, oldest first, and the id's calls that ended once
    registered whose provider disconnect is under way, which the next
    connect waits for (RMK-2480)."""

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    holder: _CallState | None = None
    waiting: list[_CallState] = field(default_factory=list)
    disconnects: set[_CallState] = field(default_factory=set)
    disconnected: asyncio.Event = field(default_factory=asyncio.Event)

    def idle(self) -> bool:
        """Whether nothing holds the turn, waits for it, or disconnects."""
        return not self.waiting and not self.lock.locked() and not self.disconnects

    async def wait_disconnected(self, closed: Callable[[], bool]) -> None:
        """Wait until no disconnect the turn counts is under way, or until
        *closed* says the bridge closed, which sets the event: nothing
        connects after a close. Only the connect holding the lock waits
        here, so it alone clears the event."""
        while self.disconnects and not closed():
            self.disconnected.clear()
            await self.disconnected.wait()


# ---------------------------------------------------------------------------
# Bridge
# ---------------------------------------------------------------------------


class RealtimeAVBridge:
    """Bridge a voice/video backend to a realtime voice or audio+video provider.

    Supports two video modes:

    **Provider video** (e.g. Anam full mode):
        Provider implements :class:`RealtimeAudioVideoProvider` and delivers
        both audio and video.  Video goes through the pipeline and encoder.

    **Avatar video** (e.g. OpenAI Realtime + Anam passthrough):
        Provider implements :class:`RealtimeVoiceProvider` (audio only).
        An :class:`AvatarProvider` receives the provider's TTS audio via
        ``feed_audio()`` and produces lip-synced video frames.

    In both cases, audio flows bidirectionally:

    - Backend audio → ``provider.send_audio()`` (user speech to AI)
    - Provider audio → resample → ``backend.send_audio()`` (AI speech to user)

    Example (Anam full — provider delivers audio+video)::

        bridge = RealtimeAVBridge(
            AnamRealtimeProvider(config), sip,
            encoder=PyAVVideoEncoder(fps=25),
        )

    Example (OpenAI + Anam avatar — provider delivers audio, avatar renders video)::

        bridge = RealtimeAVBridge(
            OpenAIRealtimeProvider(api_key="..."), sip,
            avatar=AnamAvatarProvider(anam_config),
            encoder=PyAVVideoEncoder(fps=25),
        )

    Args:
        provider: The realtime voice provider. Can be audio-only
            (:class:`RealtimeVoiceProvider`) or audio+video
            (:class:`RealtimeAudioVideoProvider`).
        backend: The voice backend (and optionally video backend).
        avatar: Optional :class:`AvatarProvider` for lip-synced video
            from the provider's audio output.  Used when the provider
            is audio-only (e.g. OpenAI Realtime + Anam passthrough).
        video_pipeline: Optional video processing pipeline applied to
            video frames before encoding (resize, filters, vision).
        encoder: Optional video encoder for outbound video.
        connecting_frame: Optional :class:`VideoFrame` shown while
            the provider negotiates (3-5s for WebRTC).
        connecting_fps: Frame rate for the connecting placeholder (default: 5).
        provider_sample_rate: Sample rate of provider audio output (Hz).
            Anam outputs 48000, OpenAI outputs 24000.  Default: 24000.
        video_fps: Frames per second for RTP timestamp calculation.
        on_call: Callback when a new call is connected. A call the backend
            answers and the bridge refuses (closed, or its connect failed)
            is hung up and never handed to it; nor is a call hung up before
            it connected, whose end ``on_call_ended`` has reported.
        on_call_ended: Callback ``(session_id, video_frames, audio_chunks)``.
        on_transcription: Callback ``(role, text, is_final)``.
        on_video_detection: Callback ``(event)`` for each detection a filter
            of ``video_pipeline`` emits: a :class:`VideoDetectionEvent` whose
            ``session`` is the call it was seen on. It may be async; a failure
            is logged and the video goes on. Without it, detections are
            dropped.
    """

    def __init__(
        self,
        provider: RealtimeVoiceProvider,
        backend: VoiceBackend,
        *,
        avatar: AvatarProvider | None = None,
        video_pipeline: VideoPipelineConfig | None = None,
        encoder: VideoEncoderProvider | None = None,
        connecting_frame: VideoFrame | None = None,
        connecting_fps: int = 5,
        provider_sample_rate: int = 24000,
        system_prompt: str | None = None,
        voice: str | None = None,
        video_fps: int = 25,
        on_call: Callable[[VoiceSession], Any] | None = None,
        on_call_ended: Callable[[str, int, int], Any] | None = None,
        on_transcription: Callable[[str, str, bool], Any] | None = None,
        on_video_detection: Callable[[VideoDetectionEvent], Any] | None = None,
    ) -> None:
        self._provider = provider
        self._backend = backend
        self._video = backend.video if isinstance(backend, AudioVideoBackend) else None
        self._avatar = avatar
        self._avatar_call: _CallState | None = None
        self._avatar_owner = object()
        self._avatar_heard = False
        self._encoder = encoder
        self._encoder_owner: object | None = None
        self._encode_lock = threading.Lock()
        self._connecting_frame = connecting_frame
        self._connecting_fps = connecting_fps
        self._provider_rate = provider_sample_rate
        self._system_prompt = system_prompt
        self._voice = voice
        self._video_fps = video_fps
        self._calls: dict[str, _CallState] = {}
        # Some transports send an unregistered copy for every audio block.
        # Remember actual call objects only while something still holds them.
        self._known_sessions: WeakValueDictionary[int, VoiceSession] = WeakValueDictionary()
        # The session ids with a connect under way, and the calls waiting
        # for it: one connect of a session id at a time (RMK-2449).
        self._turns: dict[str, _ConnectTurn] = {}
        # Set at the start of close(): a closed bridge connects no call.
        self._closed = False
        # The event loop the calls connect on, where a hang-up a backend
        # reports from a thread of its own is run (RMK-2495).
        self._loop: asyncio.AbstractEventLoop | None = None
        # The session id of each call ended as the provider's audio found
        # its backend session gone, until the backend reports its late
        # hang-up: a hang-up of that id is told by its session (RMK-2495).
        # A backend that never reports one (RTP's, the local one, or one
        # whose session the application ended itself) leaves its id here
        # until close(): one id per such call.
        self._gone: set[str] = set()
        # Held while the avatar starts or closes, so that two calls start
        # it once and close() ends with it stopped.
        self._avatar_lock = asyncio.Lock()
        self._video_taps: list[Callable[..., Any]] = []
        self._on_call = on_call
        self._on_call_ended = on_call_ended
        self._on_transcription = on_transcription
        self._on_video_detection = on_video_detection

        # Build video pipeline if configured
        if video_pipeline is not None and (
            video_pipeline.decoder
            or video_pipeline.resizer
            or video_pipeline.transforms
            or video_pipeline.filters
        ):
            self._video_pipeline: VideoPipeline | None = VideoPipeline(video_pipeline)
        else:
            self._video_pipeline = None
        self._video_pipeline_config = video_pipeline

        # Thread pool for H.264 encoding — avoids blocking the event loop
        # which would starve audio callbacks and cause dropped/delayed audio.
        self._encode_pool: concurrent.futures.ThreadPoolExecutor | None = (
            concurrent.futures.ThreadPoolExecutor(max_workers=1) if encoder else None
        )

        # Wire provider audio → backend + avatar
        provider.on_audio(self._on_provider_audio)
        provider.on_transcription(self._on_provider_transcription)

        # Wire video source: either from provider (RealtimeAudioVideoProvider)
        # or from avatar (AvatarProvider in passthrough mode)
        if isinstance(provider, RealtimeAudioVideoProvider):
            provider.on_video(self._on_provider_video)
        if avatar is not None:
            provider.on_response_end(self._on_provider_response_end)

        # Wire backend → provider
        backend.on_audio_received(self._on_backend_audio)
        backend.on_client_disconnected(self._on_backend_disconnect)

        # Auto-register on_call if backend supports it (SIP's)
        on_call_method = getattr(backend, "on_call", None)
        if on_call_method is not None:
            on_call_method(self._on_backend_call)

    # -- Public API ------------------------------------------------------------

    def add_video_tap(self, callback: Callable[..., Any]) -> None:
        """Register a tap that receives every provider video frame."""
        self._video_taps.append(callback)

    async def _send_connecting_loop(self, state: _CallState) -> None:
        """Send a placeholder frame while the provider negotiates."""
        if self._connecting_frame is None or self._encoder is None:
            return
        interval = 1.0 / self._connecting_fps
        try:
            while not state.closed:
                self._send_encoded_video(state, self._connecting_frame)
                await asyncio.sleep(interval)
        except asyncio.CancelledError:
            pass

    async def connect(
        self,
        backend_session: VoiceSession,
        *,
        participant_id: str | None = None,
    ) -> VoiceSession:
        """Manually connect a backend session to the provider.

        Use this for backends that don't fire ``on_call`` (e.g. local mic).
        For SIP's backend, connections are automatic via ``on_call``.
        A call that fails to connect, or whose connect is cancelled, is
        forgotten: its caller's audio no longer reaches the provider, nor the
        avatar's video the caller, and its hang-up calls no ``on_call_ended``.
        After the provider's connect failed or was cancelled, the call is
        forgotten, then the provider's session disconnected; so is the
        session of a call hung up while the provider connected it, once
        connected. A cancellation waits for that disconnect 5 s at most,
        which a provider whose close chains several waits (OpenAI Live's)
        can outlast.

        A provider keys a session by its id, so one session id holds one
        call: a connect of a session id whose call is connected or still
        connecting is refused, not reconciled, as SIP's backend refuses an
        INVITE for a session id in use (RMK-2479). It raises at once,
        connects nothing, and leaves that call as it is. A call ended
        (hung up, disconnected, its backend session gone, or its connect
        failed or cancelled) frees its session id: a connect of the id
        then waits until the ended call's connect has rolled back and the
        provider's disconnect of its session has ended, as that
        disconnect, run by the id beside the new call, would close the new
        call's connection. A ``close()`` ends that wait at once. A call
        hung up while it waits is never connected: its provider session is
        returned as it was built. A cancellation ends the wait at once. A
        call SIP's backend hands the bridge (``on_call``) is not refused
        here: the backend refuses an INVITE for a session id it holds.

        Returns:
            The provider-side VoiceSession.

        Raises:
            RuntimeError: A call of the session id is connected or
                connecting; nothing is connected, and that call is left as
                it is. Or the bridge is closed, or closed before the call
                connected, or while it waited for the ended call of its
                session id; the call is dropped and the avatar left as
                ``close()`` leaves it, stopped.
            Exception: The avatar's start failed: its error. Or the bridge
                closed during a start that returned, and the avatar's stop
                then failed: the stop's error. After a start that failed or
                was cancelled, a stop that fails is logged instead. Or the
                caller hung up while the provider connected the call, and
                the provider's disconnect of its session then failed: the
                disconnect's error, logged instead once connect() is
                cancelled.
        """
        session_id = backend_session.id
        if self._closed:
            raise RuntimeError("RealtimeAVBridge is closed")
        if self._in_use(session_id):
            raise _SessionIdInUseError("RealtimeAVBridge", session_id, holder="call")
        state = _new_call(backend_session, participant_id)
        await self._connect(state)
        return state.provider_session

    def _in_use(self, session_id: str) -> bool:
        """Whether a call of *session_id* is connected or connecting: one of
        the calls, or waiting for its session id's turn, and not ended. A
        call that ended does not count while its connect rolls back or the
        provider disconnects its session: :meth:`connect` waits for them. A
        call woken from that wait and not yet run still waits: its turn
        stays (:meth:`_forget_turn_if_idle`)."""
        call = self._calls.get(session_id)
        if call is not None and not call.closed:
            return True
        turn = self._turns.get(session_id)
        return turn is not None and any(not waiting.closed for waiting in turn.waiting)

    async def _connect(self, state: _CallState) -> None:
        """Connect *state*'s call as :meth:`connect` does, *state* built by
        the caller, who can then tell a call refused from one hung up
        meanwhile (``state.closed``)."""
        self._loop = asyncio.get_running_loop()
        if self._closed:
            raise RuntimeError("RealtimeAVBridge is closed")
        async with self._turn(state):
            if self._closed:
                raise RuntimeError("RealtimeAVBridge closed while the call connected")
            if state.closed:
                return
            call = state.backend_session
            state.tracked = self._backend.get_session(call.id) is call
            self._known_sessions[id(call)] = call
            self._calls[call.id] = state
            try:
                await self._connect_call(state)
            except BaseException:
                self._drop_call(state)
                raise

    @contextlib.asynccontextmanager
    async def _turn(self, state: _CallState) -> AsyncIterator[None]:
        """Hold the connect turn of *state*'s session id, once the connect
        under way on that id, if any, has ended (RMK-2449). Two connects of
        one id at once raced: a provider keys a session by its id, so the
        later handshake to end took the other call's place, and the
        connection it replaced stayed open. While it waits, *state* is the
        call a hang-up of its session id ends; while it holds the turn out
        of the calls (its failed connect rolling back, or dropped by close()
        or disconnect()), it is when no call waits
        (:meth:`_end_unregistered_call`). Once the lock is held, *state* still
        waits, as such, for the provider's disconnects under way of the id's
        calls that ended once registered (:meth:`_count_disconnect`), or
        until the bridge closes."""
        session_id = state.backend_session.id
        turn = self._turns.setdefault(session_id, _ConnectTurn())
        turn.waiting.append(state)
        try:
            try:
                await turn.lock.acquire()
                try:
                    await turn.wait_disconnected(lambda: self._closed)
                except BaseException:
                    turn.lock.release()
                    raise
            finally:
                turn.waiting.remove(state)
            turn.holder = state
            try:
                yield
            finally:
                turn.holder = None
                turn.lock.release()
        finally:
            # A call woken but not yet run is still waiting: the turn stays.
            self._forget_turn_if_idle(session_id, turn)

    def _forget_turn_if_idle(self, session_id: str, turn: _ConnectTurn) -> None:
        """Drop *turn*, *session_id*'s, once nothing holds it, waits for it,
        or disconnects under it."""
        if turn.idle() and self._turns.get(session_id) is turn:
            del self._turns[session_id]

    def _count_disconnect(self, state: _CallState) -> Callable[..., None]:
        """Count the provider's disconnect of *state*'s call, which ended
        once registered (hung up, during its handshake too; disconnected; or
        its backend session gone), in its session id's turn, from now: the
        next connect of that id waits for it to end (RMK-2480). A provider
        runs a disconnect by the session's id: beside a new call's connect
        of that id, it closed the new call's connection once its own awaits
        had ended, and left the ended call's open. Counted now rather than
        when it runs, as a hang-up runs it on a task of its own. Returns
        what ends the count, once however often it is called: the
        disconnect's end, or its task's when it never ran."""
        session_id = state.backend_session.id
        turn = self._turns.setdefault(session_id, _ConnectTurn())
        turn.disconnects.add(state)

        def end(*_: object) -> None:
            turn.disconnects.discard(state)
            turn.disconnected.set()
            self._forget_turn_if_idle(session_id, turn)

        return end

    async def _disconnect_counted(self, state: _CallState, end: Callable[..., None]) -> None:
        """Disconnect *state*'s provider session, then *end* its count
        (:meth:`_count_disconnect`), whatever the disconnect raised."""
        try:
            await self._provider.disconnect(state.provider_session)
        finally:
            end()

    def _disconnect_on_a_task(self, state: _CallState) -> None:
        """Run the provider's disconnect of *state*'s call on a task of its
        own, counted from now (:meth:`_count_disconnect`): a hang-up's, or
        that of a call whose backend session is gone. The count ends with
        the task even when the disconnect never ran, its task cancelled
        before its first step. Where no task can be made, no loop running on
        the caller's thread, the count is undone and the error raised: the
        disconnect is lost, but the session id is not held for good. A
        hang-up and a session found gone are run on the loop
        (:func:`_run_on`), so this guards a caller off it."""
        end = self._count_disconnect(state)
        disconnect = self._disconnect_counted(state, end)
        try:
            self._safe_create_task(disconnect, on_done=end)
        except BaseException:
            disconnect.close()
            end()
            raise

    async def _connect_call(self, state: _CallState) -> None:
        """Start the avatar, then connect *state*'s call to the provider."""
        backend_session = state.backend_session
        since = _cancel_requests()
        rate = backend_session.metadata.get("transport_sample_rate")
        if rate is not None:
            if isinstance(rate, bool) or not isinstance(rate, int) or not 0 < rate <= 0xFFFFFFFF:
                raise ValueError("Invalid transport sample rate")
            state.input_rate = rate
        state.video_track = _video_for_call(self._video, backend_session)
        if self._avatar is not None and self._has_avatar(self._avatar, state):
            await self._start_avatar()
        if self._closed:
            raise RuntimeError("RealtimeAVBridge closed while the call connected")

        # Pre-warm the SIP audio pacer so the first audio chunk isn't delayed
        ensure_pacer = getattr(self._backend, "_ensure_pacer", None)
        if ensure_pacer is not None:
            with contextlib.suppress(Exception):
                ensure_pacer(backend_session)

        t0 = time.monotonic()
        try:
            await self._connect_provider(state)
        except BaseException:
            await self._disconnect_unconnected(state, since)
            raise

        # If the backend session died during the provider negotiation
        # (e.g. SIP BYE during the 3-4s WebRTC handshake), disconnect
        # the provider immediately to stop its consume loops. The call is
        # forgotten: cut midway, the disconnect would leave the session
        # open until close() closes the provider (RMK-2446).
        if self._calls.get(backend_session.id) is not state:
            logger.info(
                "Backend session ended during provider negotiation, disconnecting",
            )
            disconnect = self._provider.disconnect(state.provider_session)
            await _finish_release(disconnect, since, _PROVIDER_DISCONNECT)
            if self._closed:
                raise RuntimeError("RealtimeAVBridge closed while the call connected")
            return

        state.connected = True
        logger.info(
            "Bridge connected: %s in %.0fms",
            backend_session.id[:8],
            (time.monotonic() - t0) * 1000,
        )

    async def _disconnect_unconnected(self, state: _CallState, since: int) -> None:
        """Forget *state*'s call, whose provider connect failed or was
        cancelled, then release what that connect may hold of its session,
        as a realtime channel rolls back a failed start. The call is
        forgotten first: meanwhile its caller's audio reaches nothing, and a
        hang-up or close() neither disconnects the session again nor reports
        the call's end. Nothing when one of them took the call first: it
        disconnected the session. The disconnect runs to its end, a task
        cancelled since *since* waiting for it a grace at most
        (:func:`_finish_release`); its error is logged: the connect's error,
        or the cancellation, is what the caller is told."""
        if not self._drop_call(state):
            return
        disconnect = self._provider.disconnect(state.provider_session)
        try:
            await _finish_release(disconnect, since, _PROVIDER_DISCONNECT)
        except Exception:
            logger.warning(
                "RealtimeAVBridge: the provider's disconnect failed after its connect failed "
                "or was cancelled",
                exc_info=True,
            )

    def _drop_call(self, state: _CallState) -> bool:
        """Forget *state*'s call, which did not connect: still registered, its
        caller's audio would reach the provider, the avatar's video its
        caller, and its hang-up would call ``on_call_ended``. Whether it was
        still this call's to forget: not when a hang-up or close() forgot it
        first."""
        session_id = state.backend_session.id
        if self._calls.get(session_id) is not state:
            return False
        del self._calls[session_id]
        self._forget_video(state)
        return True

    def _has_avatar(self, avatar: AvatarProvider, state: _CallState) -> bool:
        """Whether *state*'s call has *avatar*, taken for it here. One that
        returns its frames serves every call. The frames of an asynchronous
        one name no call: it serves its first video call, for life (RFC
        §12.8.8), and the video calls after it go without."""
        if avatar.is_async:
            if not self._is_video_call(state):
                return False
            if not avatar._claim_call(self._avatar_owner):
                logger.warning(
                    "RealtimeAVBridge: call %s goes without the avatar, which had its one "
                    "video call: an asynchronous avatar serves no other",
                    state.backend_session.id[:8],
                )
                return False
        elif self._avatar_call is not None:
            return True
        self._avatar_call = state
        self._hear_avatar(avatar)
        return True

    def _is_video_call(self, state: _CallState) -> bool:
        """Whether *state*'s call shows video. Over a backend that carries no
        video, any call may: its frames go to the taps alone."""
        return self._video is None or state.video_track is not None

    def _hear_avatar(self, avatar: AvatarProvider) -> None:
        """Register for the frames *avatar* hands over, once for all the calls
        it serves: a provider calls every callback it was ever given."""
        if not self._avatar_heard:
            avatar.on_video(self._on_avatar_video)
            self._avatar_heard = True

    async def _start_avatar(self) -> None:
        """Start the avatar for a call, once: a call that connects while
        another starts it waits for that start. Nothing once the bridge
        closed; close() waits for a start under way, then stops the avatar.
        A start the bridge closed during stops the avatar itself, whether it
        succeeds, fails or is cancelled, as close() may have given up waiting
        for it (a timeout around close()), and a failed start may leave its
        session open. After a start that failed or was cancelled, a stop
        that fails is logged, so that it does not take the place of the
        start's error or of the cancellation; after one that returned, its
        error reaches the caller, as a release's reaches close()'s. The stop
        runs to its end, a cancellation of the task waiting for it a grace
        at most (:func:`_finish_release`)."""
        if self._avatar is None:
            return
        since = _cancel_requests()
        async with self._avatar_lock:
            if self._closed or self._avatar.is_started:
                return
            try:
                await self._avatar.start(b"")
            except BaseException:
                if self._closed:
                    await _stop_after_start(self._avatar, since)
                raise
            if self._closed:
                await _finish_release(self._avatar.close(), since, _AVATAR_STOP)

    async def _connect_provider(self, state: _CallState) -> None:
        """Connect *state*'s call to the provider, sending the placeholder
        frame while it negotiates (3-5s). A failure once the bridge closed,
        which disconnected the call under way, is the closed refusal."""
        placeholder_task: asyncio.Task[None] | None = None
        if self._connecting_frame is not None and self._encoder is not None:
            placeholder_task = asyncio.create_task(
                self._send_connecting_loop(state),
                name=f"connecting_placeholder:{state.backend_session.id}",
            )
        try:
            await self._provider.connect(
                state.provider_session,
                system_prompt=self._system_prompt,
                voice=self._voice,
                input_sample_rate=state.input_rate,
                output_sample_rate=self._provider_rate,
            )
        except Exception as exc:
            if self._closed:
                raise RuntimeError("RealtimeAVBridge closed while the call connected") from exc
            raise
        finally:
            await cancel_and_wait(placeholder_task)

    async def disconnect(self, session_id: str) -> None:
        """Disconnect a bridged session. A ``connect()`` of the session id
        connects once this disconnect has ended.

        Cancelled (a timeout around it), it waits for the provider's
        disconnect of the session 5 s at most, then raises the
        cancellation: cut midway, that disconnect would leave the session
        open, and a new call of the id would connect beside it (RMK-2493).
        A provider disconnect still running then is cut and logged."""
        await self._disconnect(session_id, shielded=True)

    async def _disconnect(self, session_id: str, *, shielded: bool) -> None:
        """Forget the call of *session_id*, then have the provider disconnect
        its session, counted in the id's turn (:meth:`_count_disconnect`):
        *shielded* from the caller's cancellation as :meth:`disconnect`
        says, or cut with it, for close(), whose close of the provider ends
        every session."""
        state = self._calls.pop(session_id, None)
        if state is None:
            return
        self._forget_video(state)
        since = _cancel_requests()
        end = self._count_disconnect(state)
        disconnect = self._disconnect_counted(state, end)
        if shielded:
            await _finish_release(disconnect, since, _PROVIDER_DISCONNECT, on_done=end)
        else:
            await disconnect
        logger.info(
            "Bridge disconnected: %s (video=%d, audio=%d)",
            session_id[:8],
            state.frame_count,
            state.audio_out_count,
        )

    async def close(self) -> None:
        """Disconnect all active calls and clean up.

        A closed bridge connects no call: a ``connect()`` after this, or one
        under way, raises, and the avatar ends stopped, after a start under
        way. A ``connect()`` waiting for another connect of its session id
        raises once that connect has ended: close() does not wait for it.
        One waiting for the provider's disconnect of an ended call of that
        id raises at once. The
        provider is closed and the avatar stopped whatever a disconnect or
        the provider's close raises, and when close() is cancelled (a
        timeout around it). The caller gets the last error raised, the one
        before it as its ``__context__``: the provider's error, or the
        avatar's when its stop fails too. A close() cancelled
        while the avatar stops waits for that stop, 5 s at most, so that the
        avatar's session ends, then raises the cancellation; a stop that
        stalls longer is cut.
        """
        self._closed = True
        # A connect waiting for a disconnect raises rather than wait for it.
        for turn in self._turns.values():
            turn.disconnected.set()
        # A task already cancelled may await close() as its cleanup (a
        # shutdown's): only a cancellation of close() itself counts.
        since = _cancel_requests()
        try:
            for sid in list(self._calls):
                await self._disconnect(sid, shielded=False)
        finally:
            await self._release(since)

    async def _release(self, since: int) -> None:
        """Forget the calls left and the late hang-ups awaited, close the
        encoders and the provider, then stop the avatar and the video
        pipeline, each whatever the one before raised; *since*, the
        cancellations of the task when close() began."""
        self._calls.clear()
        self._gone.clear()
        if self._encode_pool:
            self._encode_pool.shutdown(wait=False)
        try:
            if self._encoder:
                await asyncio.to_thread(self._close_encoder)
        finally:
            await self._release_media(since)

    def _close_encoder(self) -> None:
        with self._encode_lock:
            if self._encoder is not None:
                self._encoder.close()

    async def _release_media(self, since: int) -> None:
        try:
            # The provider first, so that its sessions end without waiting
            # for an avatar's start under way below.
            await _closing(self._provider.close(), "the realtime provider's close", since)
        finally:
            try:
                await _closing(self._stop_avatar(since), "the avatar's stop", since)
            finally:
                if self._video_pipeline is not None:
                    pipeline = self._video_pipeline.aclose()
                    await _closing(pipeline, "the video pipeline's close", since)

    async def _stop_avatar(self, since: int) -> None:
        """Stop the avatar under its lock, after a start under way; while
        close() is being cancelled, not after one: that start stops the
        avatar itself once it finds the bridge closed. An asynchronous
        avatar serving another bridge's call is left to it."""
        if self._avatar is None or (
            self._avatar.is_async
            and self._avatar._call_owner is not self._avatar_owner
            and not self._avatar._claim_call(self._avatar_owner)
        ):
            return
        if _cancel_requests() > since and self._avatar_lock.locked():
            return
        async with self._avatar_lock:
            await _finish_release(self._avatar.close(), since, _AVATAR_STOP)

    # -- Backend → Provider (user audio in) ------------------------------------

    def _on_backend_audio(self, session: VoiceSession, audio: Any) -> None:
        state = self._calls.get(session.id)
        if state is None or state.closed:
            return
        # Some transports pass a copy of the call with each audio block.
        if not self._current_transport(state):
            return
        if session is not state.backend_session and (
            self._known_sessions.get(id(session)) is session
            or session.room_id != state.backend_session.room_id
            or session.channel_id != state.backend_session.channel_id
            or session.participant_id != state.backend_session.participant_id
            or session.state is VoiceSessionState.ENDED
        ):
            return
        # AudioFrame or raw bytes
        raw = audio.data if hasattr(audio, "data") else audio
        sample_rate = getattr(audio, "sample_rate", state.input_rate)

        loop = asyncio.get_running_loop()
        if loop.is_running():
            task = loop.create_task(self._forward_if_current(state, raw, sample_rate))
            task.add_done_callback(log_task_exception)

    def _current_transport(self, state: _CallState) -> bool:
        call = state.backend_session
        return self._is_up(state) and (
            not state.tracked or self._backend.get_session(call.id) is call
        )

    async def _forward_if_current(self, state: _CallState, raw: bytes, sample_rate: int) -> None:
        if self._current_transport(state):
            state.provider_session.metadata["_input_rate"] = sample_rate
            await self._provider.send_audio(state.provider_session, raw)

    async def _on_backend_call(self, sip_session: VoiceSession) -> None:
        """Handle incoming call from SIP's backend: connect it, then hand
        it to ``on_call``. The backend answered the call before this runs:
        one the bridge refuses, closed or its connect failed, is declined
        (RMK-2412); one hung up as it connected is neither declined nor
        handed on (RMK-2449). Its caller is gone, and a backend finds a call
        by its session id, which a new call of the caller may hold already:
        a decline would hang that call up."""
        caller = sip_session.metadata.get("caller", "unknown")
        logger.info("Incoming call: %s", sip_session.id[:8])
        logger.debug("Incoming call %s from %s", sip_session.id[:8], redact(caller))

        state = _new_call(sip_session, caller)
        try:
            await self._connect(state)
        except Exception as exc:
            if state.closed:
                logger.info("Call ended as it connected, not declined: %s", sip_session.id[:8])
                return
            await self._decline(sip_session, caller, exc)
            return
        if not self._is_up(state):
            logger.info("Call ended as it connected: %s", sip_session.id[:8])
            return

        if self._on_call is not None:
            result = self._on_call(sip_session)
            if hasattr(result, "__await__"):
                await result

    async def _decline(self, session: VoiceSession, caller: str, refusal: Exception) -> None:
        """Hang up a call the backend answered and the bridge refused, as an
        application rejects one right after accepting it: left up, its
        caller would hear silence. The refusal is the bridge's answer to
        the call, logged as such, not an error of the backend's handler."""
        logger.info(
            "RealtimeAVBridge declined the call %s, hanging up: %s", session.id[:8], refusal
        )
        logger.debug("The declined call %s came from %s", session.id[:8], redact(caller))
        try:
            await self._backend.disconnect(session)
        except Exception:
            logger.warning(
                "RealtimeAVBridge: hanging up the declined call %s failed",
                session.id[:8],
                exc_info=True,
            )

    def _is_up(self, state: _CallState) -> bool:
        """Whether *state*'s call is still the bridge's: not hung up, nor
        disconnected, while it connected."""
        return self._calls.get(state.backend_session.id) is state and not state.closed

    def _on_backend_disconnect(self, session: object) -> None:
        """A backend's report that *session*'s caller hung up, run on the
        loop the calls connect on (:meth:`_end_backend_call`). A backend
        that reports it from a thread of its own (SIP's, WebRTC's) has it
        run there: on that thread, the bookkeeping raced the loop's, and no
        loop ran the provider's disconnect, which was lost and its session
        left open (RMK-2495). A report once that loop has closed ends
        nothing (:func:`_run_on`)."""
        _run_on(self._loop, self._end_backend_call, session)

    def _end_backend_call(self, session: object) -> None:
        """End the call of *session*, whose caller hung up: forget it, have
        the provider disconnect its session, and report its end; or end the
        call of its id that is not connected (:meth:`_end_unregistered_call`).
        Nothing for the late hang-up of a call ended as its backend session
        was found gone (:meth:`_reports_a_gone_call`)."""
        sid = getattr(session, "id", None)
        if sid is None or self._reports_a_gone_call(sid, session):
            return
        if self._known_sessions.get(id(session)) is session and not self._holds(sid, session):
            return
        state = self._calls.pop(sid, None)
        if state is None:
            self._end_unregistered_call(sid)
            return
        self._end_call(state)

    def _reports_a_gone_call(self, session_id: str, session: object) -> bool:
        """Whether a hang-up of *session_id* reported with *session* is the
        late one of the call of that id that ended as its backend session
        was found gone: a backend may forget a call before it reports its
        hang-up, by which time a new call may hold the id. Told by the
        session: the first hang-up of the id with a session no call of the
        id holds (:meth:`_holds`) is that late one. A hang-up of an id with
        none awaited is told by its id alone, as ever."""
        if session_id not in self._gone or self._holds(session_id, session):
            return False
        self._gone.discard(session_id)
        return True

    def _holds(self, session_id: str, session: object) -> bool:
        """Whether *session* is the backend session of the call of
        *session_id*, of a call waiting for that id's turn, or of the call
        holding that turn out of the calls and not ended (its failed connect
        rolling back, or dropped by disconnect() as it connects): a hang-up
        of that one is its own, which keeps it from being declined
        (:meth:`_end_unregistered_call`). One ended holds nothing: found gone
        as it connected, its late hang-up is still awaited."""
        call = self._calls.get(session_id)
        if call is not None and call.backend_session is session:
            return True
        turn = self._turns.get(session_id)
        if turn is None:
            return False
        holder = turn.holder
        if holder is not None and not holder.closed and holder.backend_session is session:
            return True
        return any(waiting.backend_session is session for waiting in turn.waiting)

    def _end_call(self, state: _CallState) -> None:
        """End *state*'s call, forgotten: have the provider disconnect its
        session, then report its end."""
        sid = state.backend_session.id
        state.closed = True
        self._forget_video(state)
        logger.info(
            "Call ended: %s (video=%d, audio=%d)",
            sid[:8],
            state.frame_count,
            state.audio_out_count,
        )
        self._disconnect_on_a_task(state)
        self._report_end(state)

    def _end_unregistered_call(self, session_id: str) -> None:
        """End the call of *session_id* a hang-up that finds no call of its
        id connected or connecting is for: the oldest call waiting for the
        connect under way on that id, its connect then connecting nothing
        and ``on_call_ended`` reporting its end, as for a call hung up while
        the provider connected it. A call waits there only once its
        session's earlier call has ended, so the hang-up is the waiting
        call's.

        With no call waiting, the call whose connect holds the turn out of
        the calls (its failed connect rolling back, or dropped by close() or
        disconnect() as it connects) is marked ended. It is then not
        declined: a backend hangs up a call by its session id, which a new
        call of its caller may hold. Its end is not reported, as it was
        forgotten before."""
        turn = self._turns.get(session_id)
        if turn is None:
            return
        state = next((waiting for waiting in turn.waiting if not waiting.closed), None)
        if state is not None:
            state.closed = True
            logger.info("Call ended while it waited to connect: %s", session_id[:8])
            self._report_end(state)
            return
        holder = turn.holder
        if holder is not None and not holder.closed:
            holder.closed = True
            logger.info("Call ended as its connect rolled back or was dropped: %s", session_id[:8])

    def _report_end(self, state: _CallState) -> None:
        """Hand the end of *state*'s call to ``on_call_ended``."""
        if self._on_call_ended is not None:
            result = self._on_call_ended(
                state.backend_session.id,
                state.frame_count,
                state.audio_out_count,
            )
            self._run_returned(result)

    def _run_returned(self, result: Any) -> None:
        """Run what a host's callback returned, when it is awaitable, on a
        task of its own: a coroutine as that task's own, so a task cancelled
        before its first step closes it rather than leave it never awaited;
        any other awaitable (a future) awaited by the task."""
        if inspect.iscoroutine(result):
            self._safe_create_task(result)
        elif inspect.isawaitable(result):
            self._safe_create_task(_awaited(result))

    @staticmethod
    def _safe_create_task(
        coro: Any, on_done: Callable[[asyncio.Task[Any]], None] | None = None
    ) -> None:
        """Create an asyncio task, safely handling calls from non-async
        threads; *on_done*, when given, is called once the task is done."""
        try:
            task = asyncio.get_running_loop().create_task(coro)
            task.add_done_callback(log_task_exception)
            if on_done is not None:
                task.add_done_callback(on_done)
        except RuntimeError:
            # Called from a sync callback thread (a provider's or a backend's)
            loop = asyncio.get_event_loop_policy().get_event_loop()

            def _create_tracked(c: Any) -> None:
                t = loop.create_task(c)
                t.add_done_callback(log_task_exception)
                if on_done is not None:
                    t.add_done_callback(on_done)

            loop.call_soon_threadsafe(_create_tracked, coro)

    # -- Provider → Backend (AI audio/video out) -------------------------------

    def _on_provider_audio(self, session: VoiceSession, audio: bytes) -> None:
        state = self._calls.get(session.id)
        if state is None or state.closed:
            return
        # Check if backend session is still alive (SIP may have cleaned up
        # its internal state before firing the disconnect callback).
        # Only applies to backends that override get_session() with real
        # session tracking (base returns None for all IDs).
        backend_tracks = type(self._backend).get_session is not VoiceBackend.get_session
        current = self._backend.get_session(state.backend_session.id)
        if backend_tracks and (
            current is None or (state.tracked and current is not state.backend_session)
        ):
            _run_on(self._loop, self._end_gone_call, state)
            return
        if session is not state.provider_session and session is not state.backend_session:
            return
        state.audio_out_count += 1

        # Resample from provider rate to backend codec rate
        codec_rate = state.backend_session.metadata.get(
            "codec_sample_rate",
            16000,
        )
        resampled = resample_pcm(audio, self._provider_rate, codec_rate)

        self._safe_create_task(self._play_if_current(state, resampled))

        # Feed audio to avatar for lip-sync (if configured)
        avatar = self._avatar
        if (
            avatar is not None
            and avatar.is_started
            and (not avatar.is_async or self._avatar_call is state)
        ):
            for frame in avatar.feed_audio(audio, self._provider_rate):
                self._on_provider_video(state.provider_session, frame)

    async def _play_if_current(self, state: _CallState, audio: bytes) -> None:
        if self._current_transport(state):
            await self._backend.send_audio(state.backend_session, audio)

    def _end_gone_call(self, state: _CallState) -> None:
        """End *state*'s call, whose backend session the provider's audio
        found gone, as a hang-up ends it, and mark its id: still registered,
        its late hang-up would end the next call of its id
        (:meth:`_reports_a_gone_call`). Run on the loop the calls connect on
        (:func:`_run_on`): on a provider's thread of its own, no task could
        be made for the provider's disconnect, which was lost, and the end
        was not reported (RMK-2495). Nothing when the call ended meanwhile."""
        sid = state.backend_session.id
        if self._calls.get(sid) is not state or state.closed:
            return
        logger.info("Backend session gone, stopping bridge: %s", sid[:8])
        del self._calls[sid]
        self._gone.add(sid)
        self._end_call(state)

    def _on_provider_response_end(self, session: VoiceSession) -> None:
        """Signal end of response to avatar so it doesn't freeze."""
        state = self._calls.get(session.id)
        avatar = self._avatar
        if (
            state is not None
            and state.provider_session is session
            and avatar is not None
            and avatar.is_started
            and (not avatar.is_async or self._avatar_call is state)
        ):
            avatar.end_turn()

    def _on_avatar_video(self, frame: Any) -> None:
        """A callback carries no call ID, so it belongs to one call for life."""
        state = self._avatar_call
        if state is None or not self._is_up(state):
            return
        self._process_video(state, _AVATAR, frame)

    def _on_provider_video(self, session: VoiceSession, frame: Any) -> None:
        state = self._calls.get(session.id)
        if state is None or state.closed or state.provider_session is not session:
            return
        self._process_video(state, session.id, frame)

    def _process_video(self, state: _CallState, key: str, frame: Any) -> None:
        session = state.provider_session
        state.frame_count += 1

        # Run through video pipeline (resize, filters, vision) if configured
        if self._video_pipeline is not None:
            processed = self._video_pipeline.process_inbound(key, frame)
            self._dispatch_detections(key, session)
            if processed is None:
                return
            frame = processed

        # Deliver to taps (display, recording)
        for tap in self._video_taps:
            tap(session, frame)

        # Encode in thread pool to avoid blocking audio callbacks
        if self._encoder is None or self._encode_pool is None:
            return
        self._encode_pool.submit(self._send_encoded_video, state, frame)

    def _dispatch_detections(self, key: str, session: VoiceSession) -> None:
        """Hand what the filters detected on a frame to ``on_video_detection``.

        Drained on every frame, consumer or not: undrained, the detections
        pile up for the whole call.
        """
        if self._video_pipeline is None:
            return
        events = self._video_pipeline.drain_events(key)
        if self._on_video_detection is None:
            if events:
                logger.debug("Dropped %d video detection(s) for %s", len(events), key[:8])
            return
        for event in events:
            if event.data is None:
                continue
            event.data.session = session
            self._notify_detection(self._on_video_detection, event.data)

    def _notify_detection(
        self, callback: Callable[[VideoDetectionEvent], Any], event: VideoDetectionEvent
    ) -> None:
        """Call *callback* with *event*; a failure is logged, the video goes on.

        What it returns may be any awaitable (a coroutine, a future): it is
        awaited in a task of its own (:meth:`_run_returned`).
        """
        try:
            self._run_returned(callback(event))
        except Exception:
            logger.exception("on_video_detection failed (kind=%s)", event.kind)

    def _forget_video(self, state: _CallState) -> None:
        """Reset a call's state in the video pipeline as the call ends, and
        the shared avatar's once no call is left to watch it. A call that
        never connected gives the avatar back, unless it spoke to it: the
        frames of what it said may still come."""
        owns_callback = self._avatar_call is state
        if owns_callback:
            self._avatar_call = None
            if self._avatar is not None and not state.connected and not state.audio_out_count:
                self._avatar._unclaim_call(self._avatar_owner)
        if self._video_pipeline is not None:
            self._video_pipeline.reset(state.provider_session.id)
            if owns_callback:
                self._video_pipeline.reset(_AVATAR)

    def _send_encoded_video(self, state: _CallState, frame: Any) -> None:
        """Encode off the loop and write on the original call's video facet."""
        from roomkit.video.video_frame import VideoFrame

        loop = self._loop
        if (
            not isinstance(frame, VideoFrame)
            or self._encoder is None
            or state.video_track is None
            or loop is None
            or not loop.is_running()
            or not self._is_up(state)
        ):
            return
        with self._encode_lock:
            if not self._is_up(state):
                return
            # Encoders can buffer an entire frame, including across a hang-up.
            if self._encoder_owner is not state.encoder_key:
                self._encoder.reset()
                self._encoder_owner = state.encoder_key
            nals = self._encoder.encode(frame)
            if not nals:
                return
            encoded = VideoFrame(
                data=access_unit(nals),
                width=frame.width,
                height=frame.height,
                timestamp_ms=state.frame_seq * 1000.0 / self._video_fps,
                keyframe=any((nal[0] & 0x1F) == 5 for nal in nals if nal),
                sequence=state.frame_seq,
            )
            state.frame_seq += 1
        loop.call_soon_threadsafe(self._deliver_video, state, encoded)

    def _deliver_video(self, state: _CallState, frame: VideoFrame) -> None:
        track = state.video_track
        if (
            track is None
            or self._video is None
            or not self._is_up(state)
            or _video_for_call(self._video, state.backend_session) is not track
        ):
            return
        try:
            self._video.send_video_sync(track, frame)
        except Exception:
            logger.exception("Could not send the call's video frame")

    def _on_provider_transcription(
        self,
        session: VoiceSession,
        text: str,
        role: str,
        is_final: bool,
    ) -> None:
        if self._on_transcription is not None and is_final and self._transcribes(session):
            self._on_transcription(role, text, is_final)

    def _transcribes(self, session: VoiceSession) -> bool:
        """Whether a transcript of *session* is a call's: one that is up, or
        one that ended while the provider still disconnects it, which may
        hand over its last words then. Told by the session: another call may
        hold the id."""
        call = self._calls.get(session.id)
        if call is not None and call.provider_session is session:
            return not call.closed
        turn = self._turns.get(session.id)
        ending = tuple(turn.disconnects) if turn is not None else ()
        return any(state.provider_session is session for state in ending)


def _new_call(backend_session: VoiceSession, participant_id: str | None) -> _CallState:
    """The state of a call of *backend_session* to connect, with the
    provider session it is connected as; *participant_id*, its caller,
    else the backend session's."""
    caller = participant_id or backend_session.participant_id or "unknown"
    provider_session = VoiceSession(
        id=backend_session.id,
        room_id=backend_session.room_id or backend_session.id,
        participant_id=caller,
        channel_id="realtime-av-bridge",
        state=VoiceSessionState.CONNECTING,
    )
    return _CallState(backend_session=backend_session, provider_session=provider_session)


def _cancel_requests() -> int:
    """The cancellations of the running task it has not absorbed: one more
    than when close() began, and close() is being cancelled (a timeout
    around it, for one)."""
    task = asyncio.current_task()
    return task.cancelling() if task is not None else 0


async def _closing(step: Awaitable[None], what: str, since: int) -> None:
    """Await *step*, one of close()'s releases, *since* the cancellations of
    the task when close() began. Its error propagates, save while close()
    is being cancelled: it is logged then, so that it does not take the
    cancellation's place."""
    try:
        await step
    except Exception:
        if _cancel_requests() <= since:
            raise
        logger.warning("RealtimeAVBridge: %s failed as close() was cancelled", what, exc_info=True)


async def _stop_after_start(avatar: AvatarProvider, since: int) -> None:
    """Stop *avatar* after a start that failed or was cancelled once the
    bridge closed. Its error is logged rather than raised: the start's
    error, or the cancellation, is what the caller is told. *since* is as
    for :func:`_finish_release`."""
    try:
        await _finish_release(avatar.close(), since, _AVATAR_STOP)
    except Exception:
        logger.warning(
            "RealtimeAVBridge: the avatar's stop failed after its start failed or was cancelled",
            exc_info=True,
        )


async def _finish_release(
    release: Coroutine[Any, Any, None],
    since: int,
    what: str,
    on_done: Callable[[asyncio.Task[None]], None] | None = None,
) -> None:
    """Await *release*, *what* names (the avatar's stop, the provider's
    disconnect), to its end even when the task is cancelled meanwhile: cut
    midway, a release leaves a paid session open. *on_done*, when given, is
    called once the release's task is done, even cancelled before its first
    step.

    Its error is raised, as awaiting it raises it. A task cancelled since
    *since*, before the release or during it, waits for it
    ``_RELEASE_GRACE_S`` at most: a release still running then is cut and
    logged, so that no close hangs behind it. A cancellation caught during
    the release, a second one included, is raised once it ends, its error
    logged rather than raised.
    """
    loop = asyncio.get_running_loop()
    task = loop.create_task(release, name="realtime_av_bridge_release")
    if on_done is not None:
        task.add_done_callback(on_done)
    deadline = loop.time() + _RELEASE_GRACE_S if _cancel_requests() > since else math.inf
    cancelled: asyncio.CancelledError | None = None
    while not task.done() and (left := deadline - loop.time()) > 0:
        try:
            await asyncio.wait({task}, timeout=None if left == math.inf else left)
        except asyncio.CancelledError as exc:
            cancelled = cancelled or exc
            deadline = min(deadline, loop.time() + _RELEASE_GRACE_S)
    if task.done() and cancelled is None:
        task.result()
        return
    _log_release_of_cancelled(task, what)
    if cancelled is not None:
        raise cancelled


def _log_release_of_cancelled(task: asyncio.Task[None], what: str) -> None:
    """Log how *task*, the release *what* names a cancelled task waited
    for, ended: still running past its grace, it is cut; failed, its
    error."""
    if not task.done():
        task.cancel()
        task.add_done_callback(log_task_exception)
        logger.warning(
            "RealtimeAVBridge: %s outlasted its %g s grace once close(), connect() or "
            "disconnect() was cancelled, and was cut",
            what,
            _RELEASE_GRACE_S,
        )
    elif not task.cancelled() and (error := task.exception()) is not None:
        logger.warning(
            "RealtimeAVBridge: %s failed as close(), connect() or disconnect() was cancelled",
            what,
            exc_info=error,
        )


def _runs(loop: asyncio.AbstractEventLoop) -> bool:
    """Whether *loop* is the one running this thread's code."""
    try:
        return asyncio.get_running_loop() is loop
    except RuntimeError:
        return False


def _run_on[T](loop: asyncio.AbstractEventLoop | None, run: Callable[[T], None], arg: T) -> None:
    """``run(arg)`` on *loop*, the one the bridge's calls connect on: at
    once when *loop* runs this thread's code, or when no call has connected
    yet; handed to *loop* from any other thread. Nothing once *loop* has
    closed: its application has ended, no call is left on it to end, and a
    backend's thread reporting then was raised ``Event loop is closed``."""
    if loop is None or _runs(loop):
        run(arg)
    elif not loop.is_closed():
        with contextlib.suppress(RuntimeError):  # the loop closed meanwhile
            loop.call_soon_threadsafe(run, arg)


async def _awaited(awaitable: Awaitable[Any]) -> None:
    """Await *awaitable* as a coroutine, which is what a task runs."""
    await awaitable
