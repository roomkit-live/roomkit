"""The mix strategy's windows (RFC §12.7.5), private to the AudioBridge.

Each source's frames are held per listener, converted to that listener's
rate: one leg per (source, listener). At the end of each window the room's
clock takes up to one window from every leg, oldest first, and each
listener gets one mix of what it took from the others. A leg that holds
nothing is silence: a frame counts for its own duration and is never mixed
again. A leg keeps its samples in order and whole from one window to the
next, whatever the length of the frames that fed it, so that nothing is
repeated, dropped or moved at a frame's edge, but for a backlog that lasts
(DRAIN_WINDOWS).

The clock is a task on the event loop, as for the conference mixer: mixing
as each frame arrives sent every listener one mix per frame, N-1 per tick.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from roomkit.voice.audio_frame import AudioFrame

if TYPE_CHECKING:
    from roomkit.voice.pipeline.mixer.base import MixerProvider

WINDOW_MS = 20
"""One mixing window, and the cadence of a mixing room's clock."""

LEG_WINDOWS = 5
"""How many windows of audio a leg holds ahead of the mix: 100 ms.

A burst costs recency, not latency: past the bound its oldest audio goes,
never a part of the frame just held.
"""

SLACK_WINDOWS = 1
"""The audio a leg keeps beyond the window a mix takes, once a backlog is
cut: one window, which absorbs a frame arriving late against the clock."""

DRAIN_WINDOWS = 25
"""Windows in a row a leg may end holding more than twice the slack before
its backlog is cut back to the slack (500 ms).

A stalled event loop, or a source whose clock runs ahead of the mixing
clock, leaves a leg holding audio that the windows only ever take one at a
time: left alone, that delay would last the whole call. A backlog that
lasts goes, oldest first, in one cut: one skip, rather than a delay for
good or a cut in every window.
"""

IDLE_WINDOWS = 250
"""Windows with nothing held before a room's clock stands down (5 s).

The next frame forwarded starts it again: a quiet room costs no timer.
"""


@dataclass
class Leg:
    """One source's audio for one listener, at the listener's rate, waiting
    for the next window."""

    pending: bytearray
    sample_rate: int
    channels: int
    sample_width: int
    backlogged: int = 0
    """Windows in a row this leg ended holding more than twice the slack."""

    @property
    def window_bytes(self) -> int:
        frame_bytes = self.channels * self.sample_width
        return self.sample_rate * WINDOW_MS // 1000 * frame_bytes

    def hold(self, data: bytes) -> None:
        """Add a frame's samples; past the bound, the oldest audio goes."""
        self.pending.extend(data)
        overflow = len(self.pending) - max(self.window_bytes * LEG_WINDOWS, len(data))
        if overflow > 0:
            del self.pending[:overflow]

    def take(self) -> AudioFrame | None:
        """Up to one window of the samples held, oldest first, or ``None``."""
        if not self.pending:
            self.backlogged = 0
            return None
        size = min(len(self.pending), self.window_bytes)
        data = bytes(self.pending[:size])
        del self.pending[:size]
        self._drain()
        return AudioFrame(
            data=data,
            sample_rate=self.sample_rate,
            channels=self.channels,
            sample_width=self.sample_width,
        )

    def _drain(self) -> None:
        """Cut a backlog that lasted DRAIN_WINDOWS back to the slack."""
        slack = self.window_bytes * SLACK_WINDOWS
        if len(self.pending) <= 2 * slack:
            self.backlogged = 0
            return
        self.backlogged += 1
        if self.backlogged >= DRAIN_WINDOWS:
            del self.pending[: len(self.pending) - slack]
            self.backlogged = 0


@dataclass
class RoomMix:
    """One room's mix: each leg's audio waiting for a window, and its clock.

    Not thread-safe: the bridge calls it under its lock.
    """

    legs: dict[str, dict[str, Leg]] = field(default_factory=dict)
    """source session_id -> listener session_id -> what the source sent for
    that listener and no window has taken yet."""
    clock: asyncio.Task[None] | None = None
    """The room's mixing clock, while it runs."""
    starting: bool = False
    """Whether a clock was asked of the event loop from another thread."""

    def hold(self, source_id: str, frames: dict[str, AudioFrame]) -> None:
        """Hold one frame of *source_id*, converted for each listener."""
        legs = self.legs.setdefault(source_id, {})
        for listener_id, frame in frames.items():
            shape = (frame.sample_rate, frame.channels, frame.sample_width)
            leg = legs.get(listener_id)
            if leg is None or (leg.sample_rate, leg.channels, leg.sample_width) != shape:
                leg = legs[listener_id] = Leg(bytearray(), *shape)
            leg.hold(frame.data)

    def drop(self, session_id: str) -> None:
        """Release what the room holds from and for a session that left."""
        self.legs.pop(session_id, None)
        for legs in self.legs.values():
            legs.pop(session_id, None)

    def take_window(self, listener_ids: Iterable[str]) -> dict[str, list[AudioFrame]]:
        """Each listener that the others sent anything, with what each sent
        it in this window. A source whose leg holds nothing is left out: it
        contributes silence."""
        windows: dict[str, list[AudioFrame]] = {}
        for listener_id in listener_ids:
            frames = []
            for source_id, legs in self.legs.items():
                leg = legs.get(listener_id) if source_id != listener_id else None
                window = leg.take() if leg is not None else None
                if window is not None:
                    frames.append(window)
            if frames:
                windows[listener_id] = frames
        return windows


def mixed_window(mixer: MixerProvider, frames: list[AudioFrame]) -> AudioFrame | None:
    """One listener's mix of a window, or ``None`` when it is silence alone,
    which is not sent (RFC §12.7.5)."""
    if len(frames) == 1:
        mixed = frames[0]
    else:
        # A source that sent less than the others is silence for the rest.
        size = max(len(f.data) for f in frames)
        mixed = mixer.mix([_padded(f, size) for f in frames])
    if mixed.data.count(0) == len(mixed.data):
        return None
    return mixed


def _padded(frame: AudioFrame, size: int) -> AudioFrame:
    """*frame* lengthened with silence to *size* bytes."""
    if len(frame.data) >= size:
        return frame
    return AudioFrame(
        data=frame.data + bytes(size - len(frame.data)),
        sample_rate=frame.sample_rate,
        channels=frame.channels,
        sample_width=frame.sample_width,
    )


def running_loop() -> asyncio.AbstractEventLoop | None:
    """The event loop running in this thread, if any."""
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def stop_clock(clock: asyncio.Task[None] | None) -> None:
    """Cancel a room's mixing clock, from its loop or from another thread."""
    if clock is None or clock.done():
        return
    loop = clock.get_loop()
    if running_loop() is loop:
        clock.cancel()
    elif not loop.is_closed():
        loop.call_soon_threadsafe(clock.cancel)
