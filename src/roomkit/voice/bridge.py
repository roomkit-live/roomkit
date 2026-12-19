"""Audio bridge for direct session-to-session audio forwarding."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from roomkit import _clock
from roomkit.core.task_utils import log_task_exception
from roomkit.voice._bridge_mix import (
    IDLE_WINDOWS,
    WINDOW_MS,
    RoomMix,
    mixed_window,
    running_loop,
    stop_clock,
)
from roomkit.voice.pipeline.resampler.linear import LinearResamplerProvider
from roomkit.voice.pipeline.resampler.sinc import SincResamplerProvider

if TYPE_CHECKING:
    from roomkit.voice.audio_frame import AudioFrame
    from roomkit.voice.backends.base import VoiceBackend
    from roomkit.voice.base import AudioChunk, VoiceSession
    from roomkit.voice.pipeline.mixer.base import MixerProvider
    from roomkit.voice.pipeline.resampler.base import ResamplerProvider

logger = logging.getLogger("roomkit.voice.bridge")

# Synchronous filter called before forwarding each frame.
# Returns the (possibly modified) frame, or None to drop it.
BridgeFrameFilter = Callable[["VoiceSession", "AudioFrame"], "AudioFrame | None"]

# Synchronous processor called for each (target_session, frame) pair.
# Returns an AudioChunk ready for send_audio_sync.  Used by VoiceChannel
# to run outbound pipeline (recorder tap, AEC reference, resampler).
BridgeFrameProcessor = Callable[["VoiceSession", "AudioFrame"], "AudioChunk"]


@dataclass
class AudioBridgeConfig:
    """Configuration for audio bridging between voice sessions.

    Args:
        enabled: Whether bridging is active.
        max_participants: Maximum sessions per room.
        mixing_strategy: ``"forward"`` for 2-party direct forwarding,
            ``"mix"`` for N-party additive mixing, one mix per listener
            every 20 ms window.
        mixer: Mixer provider for PCM frame mixing.  Defaults to
            :class:`~roomkit.voice.pipeline.mixer.numpy.NumpyMixerProvider`
            when NumPy is available, otherwise falls back to
            :class:`~roomkit.voice.pipeline.mixer.python.PythonMixerProvider`.
    """

    enabled: bool = True
    max_participants: int = 10
    mixing_strategy: Literal["forward", "mix"] = "forward"
    mixer: MixerProvider | None = None


@dataclass
class _BridgedSession:
    """A session registered for bridging."""

    session: VoiceSession
    room_id: str
    backend: VoiceBackend
    sample_rate: int = 16000
    """Native inbound sample rate for this session (from backend/metadata)."""
    output_sample_rate: int = 16000
    """Target outbound sample rate for sending audio to this session."""


class AudioBridge:
    """Forwards audio frames between voice sessions in the same room.

    For 2-party rooms (``mixing_strategy="forward"``), audio from session A
    is sent directly to session B and vice versa.  For N-party rooms
    (``mixing_strategy="mix"``), audio from each session is mixed so that
    each participant hears all others but not themselves.

    All public methods are thread-safe — ``forward()`` is called from the
    pipeline's frame callback, or from a task on the event loop once a
    ``BEFORE_BRIDGE_AUDIO`` hook is registered (RFC §12.7.2).

    With ``"mix"``, ``forward()`` holds the frame, and each room's mixing
    clock, a task on the event loop, sends every listener one mix per 20 ms
    window, of up to a window of what each other session sent, oldest first
    (RFC §12.7.5).
    """

    def __init__(self, config: AudioBridgeConfig | None = None) -> None:
        self._config = config or AudioBridgeConfig()
        # room_id -> {session_id -> _BridgedSession}
        self._rooms: dict[str, dict[str, _BridgedSession]] = {}
        self._lock = threading.Lock()
        self._frame_filter: BridgeFrameFilter | None = None
        self._frame_processor: BridgeFrameProcessor | None = None
        # Mixing buffers for "mix" strategy
        self._mix_buffers: dict[str, RoomMix] = {}
        # The loop the mixing clocks run on, for a frame forwarded from
        # another thread: the one sessions were added on.
        self._loop: asyncio.AbstractEventLoop | None = None
        self._warned_no_loop = False
        # Mixer: explicit > auto-detect (numpy > python)
        self._mixer = self._config.mixer or _get_default_mixer()
        # This bridge's own: the default keeps each leg's last samples for
        # its next frame, and a leg is one bridge's, released with it.
        self._resampler = _default_resampler()

    @property
    def config(self) -> AudioBridgeConfig:
        return self._config

    def set_frame_filter(self, fn: BridgeFrameFilter | None) -> None:
        """Set a synchronous filter called before forwarding each frame.

        The filter receives ``(source_session, frame)`` and returns the
        frame (possibly modified) or ``None`` to drop it.  Runs inside
        :meth:`forward`, in whichever context calls it — must complete in
        < 1ms.
        """
        self._frame_filter = fn

    def set_frame_processor(self, fn: BridgeFrameProcessor | None) -> None:
        """Set a processor for outbound frames before sending.

        The processor receives ``(target_session, frame)`` and returns
        an ``AudioChunk`` ready for ``send_audio_sync``.  Used by
        VoiceChannel to run the outbound pipeline (recorder tap, AEC
        reference, resampler) on bridged audio.
        """
        self._frame_processor = fn

    def add_session(
        self,
        session: VoiceSession,
        room_id: str,
        backend: VoiceBackend,
    ) -> None:
        """Register a session for audio bridging.

        A session bridged in another room leaves it once this one has taken
        it: refused, it stays there.

        Args:
            session: The voice session to bridge.
            room_id: The room this session belongs to.
            backend: The backend used to send audio to this session.

        Raises:
            RuntimeError: If the room has reached ``max_participants``.
        """
        sample_rate = session.metadata.get("input_sample_rate", 16000)
        output_rate = session.metadata.get("output_sample_rate", sample_rate)
        with self._lock:
            room = self._rooms.setdefault(room_id, {})
            if session.id not in room and len(room) >= self._config.max_participants:
                raise RuntimeError(
                    f"Room {room_id} has reached max bridge participants "
                    f"({self._config.max_participants})"
                )
            peers, stopped = ([], None) if session.id in room else self._take_out(session.id)
            room[session.id] = _BridgedSession(
                session=session,
                room_id=room_id,
                backend=backend,
                sample_rate=sample_rate,
                output_sample_rate=output_rate,
            )
            if self._config.mixing_strategy == "mix":
                self._mix_buffers.setdefault(room_id, RoomMix())
                self._loop = running_loop() or self._loop
            logger.info(
                "Bridge: added session %s to room %s (%d participants, in=%d out=%d)",
                session.id,
                room_id,
                len(room),
                sample_rate,
                output_rate,
            )
        stop_clock(stopped)
        self._release_legs(session.id, peers)

    def remove_session(self, session_id: str) -> None:
        """Unregister a session from audio bridging.

        Args:
            session_id: The session to remove.
        """
        with self._lock:
            peers, stopped = self._take_out(session_id)
        stop_clock(stopped)
        self._release_legs(session_id, peers)

    def forward(self, session: VoiceSession, frame: AudioFrame) -> None:
        """Forward audio from this session to other sessions in the room.

        For ``"forward"`` strategy: sends the source frame directly to
        every other session.  For ``"mix"`` strategy: holds the frame for
        the room's mixing windows; at the end of each, each target receives
        one mix of up to a window of what each *other* session sent, oldest
        first (never its own audio); a session that sent nothing counts as
        silence, and a mix of silence alone is not sent.

        Args:
            session: The source session.
            frame: The processed audio frame to forward.
        """
        if not self._config.enabled:
            return

        # Pre-forward frame filter (set_frame_filter); it fires no hook
        if self._frame_filter is not None:
            filtered = self._frame_filter(session, frame)
            if filtered is None:
                return  # frame dropped
            frame = filtered

        if self._config.mixing_strategy == "mix":
            self._forward_mix(session, frame)
        else:
            self._forward_direct(session, frame)

    def get_participant_count(self, room_id: str) -> int:
        """Return the number of bridged sessions in a room."""
        with self._lock:
            room = self._rooms.get(room_id)
            return len(room) if room else 0

    def get_bridged_sessions(self, room_id: str) -> list[tuple[VoiceSession, VoiceBackend]]:
        """Return ``(session, backend)`` pairs for all sessions in a room."""
        with self._lock:
            room = self._rooms.get(room_id)
            if not room:
                return []
            return [(bs.session, bs.backend) for bs in room.values()]

    def get_session_backend(self, session_id: str) -> VoiceBackend | None:
        """Return the backend registered for a bridged session, or ``None``."""
        with self._lock:
            for room in self._rooms.values():
                bs = room.get(session_id)
                if bs is not None:
                    return bs.backend
        return None

    def close(self) -> None:
        """Remove all sessions and clean up."""
        with self._lock:
            self._rooms.clear()
            clocks = [buf.clock for buf in self._mix_buffers.values()]
            self._mix_buffers.clear()
        for clock in clocks:
            stop_clock(clock)
        self._resampler.reset()

    # ------------------------------------------------------------------
    # Forward strategy: send source frame directly to each target
    # ------------------------------------------------------------------

    def _forward_direct(self, session: VoiceSession, frame: AudioFrame) -> None:
        with self._lock:
            room_id = self._find_room_id(session.id)
            targets = self._get_targets(session.id)

        if not targets or room_id is None:
            return

        for target in targets:
            self._send_to_target(session, target, frame)
        with self._lock:
            gone = self._gone_legs(room_id, session.id, [t.session.id for t in targets])
        self._release_rebuilt(session.id, gone)

    # ------------------------------------------------------------------
    # Mix strategy: hold the frame, send each target one mix per window
    # ------------------------------------------------------------------

    def _forward_mix(self, session: VoiceSession, frame: AudioFrame) -> None:
        with self._lock:
            room_id = self._find_room_id(session.id)
            buf = self._mix_buffers.get(room_id) if room_id is not None else None
            if room_id is None or buf is None:
                return
            listeners = [bs for sid, bs in self._rooms[room_id].items() if sid != session.id]
        # This frame at each listener's rate, converted once, here: a leg is
        # one continuous signal, fed by its own source's frames alone.
        # Converted before mixing, so that the samples are aligned in time.
        legs = {bs.session.id: self._for_listener(session.id, bs, frame) for bs in listeners}
        with self._lock:
            # A session that left meanwhile, from another thread, is not
            # mixed: its frame is not held, or it would be for good.
            gone = self._gone_legs(room_id, session.id, list(legs))
            held = {sid: f for sid, f in legs.items() if sid not in gone}
            if held and self._mix_buffers.get(room_id) is buf:
                buf.hold(session.id, held)
                self._start_clock(room_id, buf)
        self._release_rebuilt(session.id, gone)

    def _start_clock(self, room_id: str, buf: RoomMix) -> None:
        """Start the room's mixing clock unless it runs (caller holds lock).

        On the event loop it starts here; from another thread it is asked
        of the loop sessions were added on.
        """
        if (buf.clock is not None and not buf.clock.done()) or buf.starting:
            return
        loop = running_loop()
        if loop is not None:
            buf.clock = loop.create_task(self._run_clock(room_id, buf))
            buf.clock.add_done_callback(log_task_exception)
            return
        loop = self._loop
        if loop is None or loop.is_closed():
            if not self._warned_no_loop:
                self._warned_no_loop = True
                logger.warning(
                    "Bridge: no event loop runs room %s's mixing clock; its audio is not mixed",
                    room_id,
                )
            return
        buf.starting = True
        loop.call_soon_threadsafe(self._start_clock_on_loop, room_id, buf)

    def _start_clock_on_loop(self, room_id: str, buf: RoomMix) -> None:
        with self._lock:
            buf.starting = False
            if self._mix_buffers.get(room_id) is buf:
                self._start_clock(room_id, buf)

    async def _run_clock(self, room_id: str, buf: RoomMix) -> None:
        """The room's mixing clock: at the end of each window, every listener
        gets one mix of up to a window of what each other session sent.

        Deadlines count whole windows from the clock's start. The first
        window ends one window after the frame that started the clock, which
        gives each leg a frame of slack against arrival jitter. A stall of
        the loop restarts the count from now rather than catch up in a burst
        of windows; the backlog it leaves is the legs' to cut (Leg).

        Deadlines are counted in nanoseconds: counted in float seconds, a
        window's deadline can round past the end of that window once a float
        second no longer resolves a nanosecond (RMK-2411).
        """
        window_ns = WINDOW_MS * 1_000_000
        start = _clock.monotonic_ns()
        windows = idle = 0
        while True:
            windows += 1
            deadline = start + windows * window_ns
            delay = deadline - _clock.monotonic_ns()
            if delay > 0:
                await _clock.sleep(delay / 1_000_000_000)
            if _clock.monotonic_ns() - deadline >= window_ns:
                start, windows = _clock.monotonic_ns(), 0
            with self._lock:
                if self._mix_buffers.get(room_id) is not buf:
                    return
                listeners = self._rooms.get(room_id, {})
                jobs = [(listeners[sid], f) for sid, f in buf.take_window(list(listeners)).items()]
                idle = 0 if jobs else idle + 1
                if idle >= IDLE_WINDOWS:
                    buf.clock = None
                    return
            for target, frames in jobs:
                self._send_mix(target, frames)

    def _send_mix(self, target: _BridgedSession, frames: list[AudioFrame]) -> None:
        """Mix one window for *target* and send it, unless it is silence alone."""
        try:
            mixed = mixed_window(self._mixer, frames)
        except Exception:
            logger.exception("Bridge: failed to mix audio for %s", target.session.id)
            return
        if mixed is not None:
            self._deliver(target, mixed, source_id="mix")

    # ------------------------------------------------------------------
    # Shared send logic
    # ------------------------------------------------------------------

    def _send_to_target(
        self,
        source: VoiceSession,
        target: _BridgedSession,
        frame: AudioFrame,
    ) -> None:
        try:
            # Always resample to the target's output rate before processing
            frame = self._for_listener(source.id, target, frame)
        except Exception:
            logger.exception(
                "Bridge: failed to forward audio from %s to %s",
                source.id,
                target.session.id,
            )
            return
        self._deliver(target, frame, source_id=source.id)

    def _deliver(self, target: _BridgedSession, frame: AudioFrame, *, source_id: str) -> None:
        """Run *frame*, at *target*'s rate, through the processor and send it."""
        try:
            if self._frame_processor is not None:
                chunk = self._frame_processor(target.session, frame)
            else:
                chunk = self._frame_to_chunk(frame)
            target.backend.send_audio_sync(target.session, chunk)
        except Exception:
            logger.exception(
                "Bridge: failed to forward audio from %s to %s",
                source_id,
                target.session.id,
            )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _find_room_id(self, session_id: str) -> str | None:
        """Find room for a session (caller holds lock)."""
        for room_id, room in self._rooms.items():
            if session_id in room:
                return room_id
        return None

    def _take_out(self, session_id: str) -> tuple[list[str], asyncio.Task[None] | None]:
        """Take a session out of its room, if any (caller holds lock). Returns
        the peers it leaves there, and the mixing clock of a room it leaves
        empty, for the caller to release without the lock."""
        room_id = self._find_room_id(session_id)
        if room_id is None:
            return [], None
        room = self._rooms[room_id]
        del room[session_id]
        buf = self._mix_buffers.get(room_id)
        if buf is not None:
            buf.drop(session_id)
        logger.info("Bridge: removed session %s from room %s", session_id, room_id)
        if room:
            return list(room), None
        del self._rooms[room_id]
        gone = self._mix_buffers.pop(room_id, None)
        return [], gone.clock if gone is not None else None

    def _get_targets(self, source_id: str) -> list[_BridgedSession]:
        """Get target sessions for forwarding (caller holds lock)."""
        for room in self._rooms.values():
            if source_id in room:
                return [bs for sid, bs in room.items() if sid != source_id]
        return []

    def _for_listener(
        self, source_id: str, listener: _BridgedSession, frame: AudioFrame
    ) -> AudioFrame:
        """*frame* from *source_id*, at *listener*'s output rate.

        Each (source, listener) leg is a stream of its own in the resampler:
        on the mixing path a listener takes a frame from each of the other
        participants, and keying on the listener alone would hand them all
        the same history, the conference defect one layer down.
        """
        rate = listener.output_sample_rate
        if frame.sample_rate == rate:
            return frame
        return self._resampler.resample(
            frame,
            target_rate=rate,
            target_channels=frame.channels,
            target_width=frame.sample_width,
            stream=_mix_stream(source_id, listener.session.id),
        )

    def _release_legs(self, session_id: str, peers: list[str]) -> None:
        """Drop what the resampler kept of the legs to and from a departed session."""
        for peer in peers:
            self._resampler.reset(_mix_stream(session_id, peer))
            self._resampler.reset(_mix_stream(peer, session_id))

    def _gone_legs(self, room_id: str, source_id: str, listener_ids: list[str]) -> list[str]:
        """The listeners of *source_id*'s legs that are no longer both bridged (caller holds lock).

        A frame is converted outside the lock, and ``remove_session`` may
        run meanwhile from another thread, after the legs' release: what
        the conversion rebuilt for them would stay.
        """
        room = self._rooms.get(room_id, {})
        if source_id not in room:
            return listener_ids
        return [sid for sid in listener_ids if sid not in room]

    def _release_rebuilt(self, source_id: str, listener_ids: list[str]) -> None:
        """Drop the legs a conversion rebuilt after their session left."""
        for listener_id in listener_ids:
            self._resampler.reset(_mix_stream(source_id, listener_id))

    @staticmethod
    def _frame_to_chunk(frame: AudioFrame) -> AudioChunk:
        """Convert an AudioFrame to an AudioChunk for send_audio_sync."""
        from roomkit.voice.base import AudioChunk

        return AudioChunk(
            data=frame.data,
            sample_rate=frame.sample_rate,
            channels=frame.channels,
        )


# ======================================================================
# Cached singletons (module-level, lazy)
# ======================================================================


def _mix_stream(source_id: str, target_id: str) -> str:
    """The resampler stream key for one leg of the bridge.

    One conversion per (source, target): a target mixes a frame from every
    other participant, and each of those conversions is its own continuous
    signal. Sharing a key between them is the same defect as sharing one
    between two conference lanes.

    Length-prefixed rather than joined by a separator, because session ids come
    from backends and nothing forbids one containing whatever separator was
    chosen — and two pairs colliding on a key is exactly the state-sharing this
    exists to prevent.
    """
    return f"{len(source_id)}:{source_id}:{target_id}"


def _default_resampler() -> ResamplerProvider:
    """The pipeline's default: the windowed sinc with NumPy, linear interpolation without.

    Mirrors the pipeline's own choice rather than importing its private
    factory. Without NumPy the sinc's pure-Python path costs 0.2 to 0.8 ms
    per 20 ms frame, for every leg: linear interpolation is the one cheap
    enough, at the cost of its alias and distortion.
    """
    try:
        import numpy  # noqa: F401 - only whether it is there
    except ImportError:
        return LinearResamplerProvider()
    return SincResamplerProvider()


def _get_default_mixer() -> MixerProvider:
    """Return the best available mixer: NumPy if installed, else pure Python."""
    try:
        from roomkit.voice.pipeline.mixer.numpy import NumpyMixerProvider

        return NumpyMixerProvider()
    except ImportError:
        from roomkit.voice.pipeline.mixer.python import PythonMixerProvider

        return PythonMixerProvider()
