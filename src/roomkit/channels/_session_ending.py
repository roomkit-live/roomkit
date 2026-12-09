"""End the voice sessions nobody uses any more (RFC §12.2)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Protocol

from roomkit import _clock
from roomkit.core.task_utils import cancel_and_wait
from roomkit.voice.base import VoiceSession, VoiceSessionState
from roomkit.voice.ending import SessionEnding, SessionEndReason

logger = logging.getLogger("roomkit.voice")

_NS = 1_000_000_000
# A session is looked at this often: nobody reports the end of a pause, nor of
# a task delegated from the room.
_STEP_NS = _NS
# Time for the assistant to begin its goodbye once it asked to hang up.
_GOODBYE_STARTS_NS = _NS
_GOODBYE_STEP_NS = _NS // 20


def session_ended_data(session: VoiceSession, channel_id: str) -> dict[str, str]:
    """What ``voice_session_ended`` carries: ``reason`` when the framework
    ended the session by itself."""
    data = {
        "session_id": session.id,
        "participant_id": session.participant_id,
        "channel_id": channel_id,
    }
    if session.end_reason is not None:
        data["reason"] = session.end_reason.value
    return data


class SessionEndingHost(Protocol):
    """What a voice channel knows of a session's conversation."""

    def _assistant_busy(self, session: VoiceSession) -> bool:
        """Whether the assistant speaks, prepares an answer or works: a tool,
        a delegation."""
        ...

    def _room_works(self, session: VoiceSession) -> bool:
        """Whether a task delegated from the session's room runs."""
        ...

    def _answer_expected(self, session: VoiceSession) -> bool:
        """Whether the assistant has still to say something, its goodbye for
        one."""
        ...

    def _caller_speaking(self, session: VoiceSession) -> bool:
        """Whether the caller is heard speaking now."""
        ...


@dataclass
class _Watched:
    """The last signs of one session's conversation, on the media clock."""

    session: VoiceSession
    loop: asyncio.AbstractEventLoop = field(default_factory=asyncio.get_running_loop)
    started: int = field(default_factory=_clock.monotonic_ns)
    heard: int = field(default_factory=_clock.monotonic_ns)
    answered: int = field(default_factory=_clock.monotonic_ns)
    # When the audio given to the transport will have been played.
    voice_until: int = 0
    works: int = 0
    tasks: set[asyncio.Task[None]] = field(default_factory=set)
    hanging_up: bool = False


class SessionEndings:
    """The sessions of one voice channel, and what ends each of them.

    The marks (``heard``, ``answered``, ``said``, ``cut``) may come from an
    audio thread. They only store a time.
    """

    def __init__(self, ending: SessionEnding | None, host: SessionEndingHost) -> None:
        self._ending = ending if ending != SessionEnding() else None
        self._host = host
        self._watched: dict[str, _Watched] = {}
        self._closed = False

    # -- The conversation ------------------------------------------------------

    def heard(self, session_id: str) -> None:
        """The caller spoke."""
        if watched := self._watched.get(session_id):
            watched.heard = _clock.monotonic_ns()

    def answered(self, session_id: str) -> None:
        """The assistant spoke or worked."""
        if watched := self._watched.get(session_id):
            watched.answered = _clock.monotonic_ns()

    def said(self, session_id: str, seconds: float) -> None:
        """The assistant's voice went to the transport, *seconds* of it, which
        may be ahead of what is played."""
        if watched := self._watched.get(session_id):
            start = max(watched.voice_until, _clock.monotonic_ns())
            watched.voice_until = start + round(seconds * _NS)

    def cut(self, session_id: str) -> None:
        """The voice sent and not yet played was dropped."""
        if watched := self._watched.get(session_id):
            watched.voice_until = min(watched.voice_until, _clock.monotonic_ns())

    @contextmanager
    def working(self, session_id: str) -> Generator[None]:
        """The assistant works for the session until the block ends."""
        watched = self._watched.get(session_id)
        if watched is None:
            yield
            return
        watched.works += 1
        try:
            yield
        finally:
            watched.works -= 1
            watched.answered = _clock.monotonic_ns()

    def is_working(self, session_id: str) -> bool:
        """Whether a block of :meth:`working` is open for the session."""
        watched = self._watched.get(session_id)
        return watched is not None and watched.works > 0

    # -- The sessions ----------------------------------------------------------

    def start(self, session: VoiceSession, end: Callable[[], Awaitable[None]]) -> None:
        """Follow *session*, active from now on, and *end* it when it is due.
        A session followed already (bound again) is followed on as it was."""
        followed = self._watched.get(session.id)
        if self._closed or (followed is not None and followed.session is session):
            return
        # Another session under its id: the watch of the first one ends.
        self.stop(session.id)
        watched = self._watched[session.id] = _Watched(session)
        if self._ending is not None:
            self._spawn(watched, self._end_when_due(watched, self._ending, end), "ending")

    def stop(self, session_id: str) -> None:
        """Forget a session that ends, whoever ends it."""
        watched = self._watched.pop(session_id, None)
        if watched is None:
            return
        # The transport may report the end from a thread of its own. The task
        # that ends the session may run this: it is not its to cancel.
        try:
            current = asyncio.current_task()
        except RuntimeError:
            with contextlib.suppress(RuntimeError):  # the loop closed meanwhile
                watched.loop.call_soon_threadsafe(_cancel, watched.tasks, None)
            return
        _cancel(watched.tasks, current)

    async def close(self) -> None:
        """Follow no session any more, the channel closing: what waits to end
        one is cut, and waited for."""
        self._closed = True
        watched = list(self._watched.values())
        self._watched.clear()
        await cancel_and_wait(
            *(task for each in watched for task in each.tasks), log_errors_to=logger
        )

    def hang_up(
        self, session: VoiceSession, within: float, end: Callable[[], Awaitable[None]]
    ) -> bool:
        """End *session* once the assistant has said goodbye, *within* seconds."""
        watched = self._watched.get(session.id)
        if watched is None:
            return False
        # An end already begun goes on: cutting the task that runs it would
        # leave the session half ended.
        if not watched.hanging_up and watched.session.end_reason is None:
            watched.hanging_up = True
            # The end is bounded from here: a silence must not cut the goodbye.
            _cancel(watched.tasks, None)
            self._spawn(watched, self._end_after_goodbye(watched, within, end), "hang_up")
        return True

    def _spawn(self, watched: _Watched, work: Awaitable[None], name: str) -> None:
        task = asyncio.ensure_future(work)
        task.set_name(f"voice_{name}:{watched.session.id}")
        watched.tasks.add(task)
        task.add_done_callback(watched.tasks.discard)

    async def _end_when_due(
        self, watched: _Watched, ending: SessionEnding, end: Callable[[], Awaitable[None]]
    ) -> None:
        session = watched.session
        held = False
        while True:
            due, reason = self._due(watched, ending)
            wait = due - _clock.monotonic_ns()
            if wait > 0:
                await _clock.sleep(min(wait, _STEP_NS) / _NS)
            elif reason is SessionEndReason.MAX_DURATION or not self._in_use(watched, reason):
                break
            was_held = held
            held = session.state is not VoiceSessionState.ACTIVE or self._host._room_works(session)
            # The whole delay starts again once it is seen over.
            if held or was_held:
                self._exchange(watched)
        await self._end(watched, reason, end)

    def _due(self, watched: _Watched, ending: SessionEnding) -> tuple[int, SessionEndReason]:
        """The first condition that will be met if nothing more happens."""
        answered = max(watched.answered, watched.voice_until)
        conditions = (
            (max(watched.heard, answered), ending.silence_seconds, SessionEndReason.SILENCE),
            (answered, ending.unanswered_seconds, SessionEndReason.UNANSWERED),
            (watched.started, ending.max_duration_seconds, SessionEndReason.MAX_DURATION),
        )
        return min(
            (since + round(seconds * _NS), reason)
            for since, seconds, reason in conditions
            if seconds is not None
        )

    def _in_use(self, watched: _Watched, reason: SessionEndReason) -> bool:
        """Whether something holds a session that is due; its delay restarts."""
        session = watched.session
        if self._host._assistant_busy(session):
            self._exchange(watched)
            return True
        if reason is SessionEndReason.SILENCE and self._host._caller_speaking(session):
            self.heard(session.id)
            return True
        return False

    @staticmethod
    def _exchange(watched: _Watched) -> None:
        watched.heard = watched.answered = _clock.monotonic_ns()

    async def _end_after_goodbye(
        self, watched: _Watched, within: float, end: Callable[[], Awaitable[None]]
    ) -> None:
        """Wait for the end of what the assistant says, unless the caller
        speaks: an answer to them would only delay the end."""
        asked = _clock.monotonic_ns()
        limit = asked + round(within * _NS)
        while (now := _clock.monotonic_ns()) < limit:
            speaking = watched.voice_until > now or self._host._answer_expected(watched.session)
            # Not before it had time to begin: the transcript of the words that
            # asked for the end may still come.
            begun = asked + _GOODBYE_STARTS_NS
            if now >= begun and (not speaking or watched.heard > begun):
                break
            await _clock.sleep(min(_GOODBYE_STEP_NS, limit - now) / _NS)
        await self._end(watched, SessionEndReason.HANG_UP, end)

    async def _end(
        self, watched: _Watched, reason: SessionEndReason, end: Callable[[], Awaitable[None]]
    ) -> None:
        session = watched.session
        if self._watched.get(session.id) is not watched or session.end_reason is not None:
            return
        session._end_reason = reason
        logger.info("Ending voice session %s: %s", session.id, reason)
        try:
            await end()
        except Exception:
            logger.exception("Could not end voice session %s", session.id)


def _cancel(tasks: set[asyncio.Task[None]], spared: asyncio.Task[None] | None) -> None:
    for task in tuple(tasks):
        if task is not spared:
            task.cancel()
