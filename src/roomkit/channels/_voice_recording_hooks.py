"""Voice channel mixin — announce the pipeline's recordings (RFC §17.6).

The audio pipeline starts a session's recording when the session becomes
active and stops it when the session ends. This mixin turns those two pipeline
callbacks into ``ON_RECORDING_STARTED`` / ``ON_RECORDING_STOPPED`` and their
framework events. ``VoiceChannel`` and ``RealtimeVoiceChannel`` record through
the same pipeline, so they announce through this one implementation; each
supplies only how it finds a session's room, its span and its task scheduler.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Coroutine, Generator
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from roomkit.channels._room_hooks import RoomHooks
from roomkit.core.exceptions import KitClosedError
from roomkit.core.task_utils import CLOSE_WAIT_S, spared_by_close, wait_for_unspared
from roomkit.models.enums import HookTrigger
from roomkit.telemetry.context import reset_span, set_current_span
from roomkit.voice.events import RecordingStartedEvent, RecordingStoppedEvent

if TYPE_CHECKING:
    from roomkit.core.framework import RoomKit
    from roomkit.voice.base import VoiceSession
    from roomkit.voice.pipeline.engine import AudioPipeline

logger = logging.getLogger("roomkit.voice")

_STOPPED = "recording_stopped:"
"""The name a recording-stopped announcement's task starts with."""


@dataclass
class _StartReport:
    """Completion shared with an early stop, including capture from a foreign thread."""

    done: Future[None] = field(default_factory=Future)
    task: asyncio.Task[Any] | None = None
    suppressed: bool = False

    def finish(self) -> None:
        if not self.done.done():
            self.done.set_result(None)

    async def before_stop(self, closing: bool) -> None:
        if closing and (self.task is None or self.task in spared_by_close()):
            # A start hook that called close cannot return before this report.
            self.suppressed = True
            return
        await asyncio.shield(asyncio.wrap_future(self.done))


@runtime_checkable
class RecordingHooksHost(Protocol):
    """Contract: what a host class provides for VoiceRecordingHooksMixin.

    Attributes:
        channel_id: Unique identifier for this channel instance.
        _framework: Reference to the RoomKit orchestrator (``None`` until
            the channel is registered).

    Methods:
        _recording_room: The room a session's recording reports to, or
            ``None`` when the session is no longer known. Called for the stop
            too, so it must still answer while the session is ending.
        _recording_span: The telemetry span to parent the hooks under.
        _schedule_recording_hook: Run a hook coroutine as a tracked task, and
            return it, but from a foreign thread.
        _scheduled_tasks: The tasks the channel tracks, the recording hooks'
            among them.
    """

    channel_id: str
    _framework: RoomKit | None
    _scheduled_tasks: set[asyncio.Task[Any]]

    def _recording_room(self, session: VoiceSession) -> str | None: ...

    def _recording_span(self, session: VoiceSession) -> str | None: ...

    def _schedule_recording_hook(
        self, coro: Coroutine[Any, Any, Any], *, name: str
    ) -> asyncio.Task[Any] | None: ...


class VoiceRecordingHooksMixin:
    """Fire the recording hooks for a voice channel's pipeline recorder.

    Host contract: :class:`RecordingHooksHost`.
    """

    channel_id: str
    _framework: RoomKit | None
    _scheduled_tasks: set[asyncio.Task[Any]]

    def _recording_room(self, session: VoiceSession) -> str | None: ...

    def _recording_span(self, session: VoiceSession) -> str | None: ...

    def _schedule_recording_hook(
        self, coro: Coroutine[Any, Any, Any], *, name: str
    ) -> asyncio.Task[Any] | None: ...

    def _wire_recording_hooks(self, pipeline: AudioPipeline) -> None:
        """Subscribe to *pipeline*'s recording start and stop."""
        self._starting_recordings: dict[tuple[str, str], _StartReport] = {}
        pipeline.on_recording_started(self._on_pipeline_recording_started)
        pipeline._recording_finalized = self._on_pipeline_recording_stopped

    def _on_pipeline_recording_started(
        self, session: VoiceSession, handle: Any
    ) -> Coroutine[Any, Any, None] | None:
        room_id = self._recording_room(session)
        if room_id is None or not self._framework:
            return None
        key = session.id, handle.id
        start = _StartReport()
        self._starting_recordings[key] = start

        async def report() -> None:
            start.task = asyncio.current_task()
            try:
                await self._fire_recording_started_hook(session, handle, room_id, start)
            finally:
                start.finish()
                if self._starting_recordings.get(key) is start:
                    del self._starting_recordings[key]

        if self._framework.hook_engine.has_hooks_for(
            room_id, HookTrigger.ON_RECORDING_STARTED, None
        ):
            # The pipeline holds the handle until this coroutine finishes. Start the
            # tracked channel work on its home loop, even when capture opened off-loop.
            return self._await_recording_start(session, report, start)
        task = self._schedule_recording_hook(report(), name=f"recording_started:{session.id}")
        if task is not None:
            start.task = task
            task.add_done_callback(lambda _: start.finish())
        return None

    async def _await_recording_start(
        self,
        session: VoiceSession,
        report: Callable[[], Coroutine[Any, Any, None]],
        start: _StartReport,
    ) -> None:
        try:
            task = self._schedule_recording_hook(report(), name=f"recording_started:{session.id}")
            if task is None:
                raise RuntimeError("Recording start hook could not be scheduled")
            start.task = task
            await task
        finally:
            start.finish()

    def _on_pipeline_recording_stopped(self, session: VoiceSession, result: Any) -> None:
        room_id = self._recording_room(session)
        if room_id is None or not self._framework:
            return
        start = self._starting_recordings.pop((session.id, result.id), None)
        report = self._schedule_recording_hook(
            self._fire_recording_stopped_hook(session, result, room_id, start),
            name=f"{_STOPPED}{session.id}",
        )
        if report is not None and self._framework._closed:
            # Stopped by the kit's close: waited for with every channel's.
            self._framework._hold_recording_report(report)

    async def _settle_recording_stops(self) -> set[asyncio.Task[Any]]:
        """Settle the ON_RECORDING_STOPPED announcements the channel's close
        started as it stopped its sessions' recordings, so the integrator
        learns where each file was written (RFC §12.10.4). The kit's close
        waits for them itself, every channel's at once, once the channels
        closed; a channel closed on its own waits for its own, within
        :data:`CLOSE_WAIT_S`. One a close is called from is not waited for.

        Returns:
            The announcements still running: the kit's work, which the
            channel's close leaves to the kit, never cut nor waited for again.
        """
        stops = {
            task
            for task in self._scheduled_tasks
            if not task.done() and task.get_name().startswith(_STOPPED)
        }
        if not stops or (self._framework is not None and self._framework._closed):
            return stops
        await wait_for_unspared(lambda: stops - spared_by_close(), timeout=CLOSE_WAIT_S)
        return {task for task in stops if not task.done()}

    @contextmanager
    def _recording_span_ctx(self, session: VoiceSession) -> Generator[None, None, None]:
        parent = self._recording_span(session)
        token = (
            set_current_span(parent, telemetry=getattr(self, "_telemetry", None))
            if parent
            else None
        )
        try:
            yield
        finally:
            if token is not None:
                reset_span(token)

    async def _fire_recording_started_hook(
        self, session: VoiceSession, handle: Any, room_id: str, start: _StartReport
    ) -> None:
        if not self._framework:
            return
        try:
            with self._recording_span_ctx(session):
                event = RecordingStartedEvent(session=session, id=handle.id, room_id=room_id)
                await RoomHooks(self._framework, room_id).fire(
                    HookTrigger.ON_RECORDING_STARTED, event
                )
                # A close one of them called has sealed the kit and closed this
                # channel, its recording stopped: recording_started is work
                # resumed into the sealed kit, refused (RFC §12.10.4).
                self._framework._refuse_once_sealed()
                if not start.suppressed:
                    await self._emit_recording_started(session, handle.id, room_id)
        except KitClosedError:
            logger.info(
                "Voice recording %s: the kit closed during its start announcement; "
                "recording_started is not told",
                handle.id,
            )
            raise
        except Exception:
            logger.exception("Error firing ON_RECORDING_STARTED hook")
            raise

    async def _fire_recording_stopped_hook(
        self, session: VoiceSession, result: Any, room_id: str, start: _StartReport | None
    ) -> None:
        if not self._framework:
            return
        try:
            with self._recording_span_ctx(session):
                event = RecordingStoppedEvent(
                    session=session,
                    id=result.id,
                    urls=tuple(result.urls),
                    duration_seconds=result.duration_seconds,
                    room_id=room_id,
                )

                async def reported() -> None:
                    if start is not None:
                        await start.before_stop(bool(self._framework and self._framework._closed))
                    await self._emit_recording_stopped(
                        session, result.id, room_id, duration_seconds=result.duration_seconds
                    )

                hooks = RoomHooks(self._framework, room_id)
                if self._framework._closed:
                    # The kit's close stopped the recording with the channel,
                    # whose close waits for this announcement within a bound:
                    # the hooks run in it, not as observers the close would
                    # cut before they ran (RMK-2561).
                    await hooks.run_async(HookTrigger.ON_RECORDING_STOPPED, event)
                    await reported()
                    return
                # The framework event once the hooks have ended, the stop not
                # waiting for them (RFC §9.3).
                await hooks.fire(HookTrigger.ON_RECORDING_STOPPED, event, then=reported)
        except Exception:
            logger.exception("Error firing ON_RECORDING_STOPPED hook")

    async def _emit_recording_started(
        self, session: VoiceSession, recording_id: str, room_id: str
    ) -> None:
        if not self._framework:
            return
        try:
            await self._framework._emit_framework_event(
                "recording_started",
                room_id=room_id,
                data={"session_id": session.id, "id": recording_id},
            )
        except Exception:
            logger.exception("Error emitting recording_started")

    async def _emit_recording_stopped(
        self,
        session: VoiceSession,
        recording_id: str,
        room_id: str,
        *,
        duration_seconds: float = 0.0,
    ) -> None:
        if not self._framework:
            return
        try:
            await self._framework._emit_framework_event(
                "recording_stopped",
                room_id=room_id,
                data={
                    "session_id": session.id,
                    "id": recording_id,
                    "duration_seconds": duration_seconds,
                },
            )
        except Exception:
            logger.exception("Error emitting recording_stopped")
