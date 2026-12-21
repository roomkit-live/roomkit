"""The agent owns shutdown and observes source activity across transports."""

from __future__ import annotations

import asyncio
import signal
import threading
from collections.abc import Callable
from typing import Any

import pytest

from roomkit import RoomKit
from roomkit.core.exceptions import SourceAlreadyAttachedError
from roomkit.providers.buzz import BuzzAgent, BuzzAgentStopCause
from roomkit.sources import BaseSourceProvider, EmitCallback, SourceStatus
from roomkit.sources.buzz import BuzzOwnerCommandCallback
from tests.conference.test_conference_realtime import until


class _Source(BaseSourceProvider):
    """Drive only the owner and lifecycle callbacks the agent subscribes to."""

    def __init__(self, channel_id: str = "buzz") -> None:
        super().__init__()
        self.channel_id = channel_id
        self.commands: list[str] = []
        self.stopped = False
        self.ended = False
        self.on_owner_command: BuzzOwnerCommandCallback | None = None
        self.listener: Callable[[], None] | None = None

    @property
    def name(self) -> str:
        return self.channel_id

    def _watch_end(self, listener: Callable[[], None] | None) -> None:
        self.listener = listener

    async def start(self, emit: EmitCallback) -> None:
        self._set_status(SourceStatus.CONNECTED)
        if self.ended and self.listener:
            self.listener()
            return
        for command in self.commands:
            assert self.on_owner_command is not None
            await self.on_owner_command(command, {})
        await self._stop_event.wait()

    async def stop(self) -> None:
        self.stopped = True
        await super().stop()


class TestBuzzAgent:
    def _agent(self, **agent_kwargs):
        source = _Source()
        kit = RoomKit()
        return kit, source, BuzzAgent(kit, [source], **agent_kwargs)

    def test_constructor_validates(self) -> None:
        with pytest.raises(ValueError, match="at least one source"):
            BuzzAgent(RoomKit(), [])
        source = _Source()
        with pytest.raises(ValueError, match="positive"):
            BuzzAgent(RoomKit(), [source], exit_after_inactivity=0)

    async def test_owner_shutdown_closes_everything(self) -> None:
        kit, source, agent = self._agent()
        source.commands = ["shutdown"]
        cause = await asyncio.wait_for(agent.run(), timeout=2)
        assert cause is BuzzAgentStopCause.OWNER_SHUTDOWN
        assert kit._closed is True
        assert source.stopped
        with pytest.raises(RuntimeError, match="single-shot"):
            await agent.run()

    async def test_inactivity_reaps_a_quiet_agent(self, monkeypatch) -> None:
        import roomkit.providers.buzz.agent as agent_module

        monkeypatch.setattr(agent_module, "_INACTIVITY_CHECK_CAP", 0.005)
        kit, source, agent = self._agent(exit_after_inactivity=0.02)
        cause = await asyncio.wait_for(agent.run(), timeout=2)
        assert cause is BuzzAgentStopCause.INACTIVITY
        assert kit._closed is True

    def _agent_and_a_deleted_community(self):
        """An agent over two sources; the first one's relay closes with
        1008 (the community is deleted) once connected."""
        deleted = _Source()
        deleted.ended = True
        other = _Source("buzz-other")
        kit = RoomKit()
        return kit, deleted, other, BuzzAgent(kit, [deleted, other])

    async def test_a_source_that_ends_by_itself_stops_the_agent(self) -> None:
        """A deleted community (close 1008) ends its source: the agent stops
        through the same graceful path, its other sources included, instead
        of serving on without it."""
        kit, _, other, agent = self._agent_and_a_deleted_community()
        cause = await asyncio.wait_for(agent.run(), timeout=2)
        assert cause is BuzzAgentStopCause.SOURCE_ENDED
        assert kit._closed is True
        assert other.stopped

    async def test_a_source_may_tell_its_end_from_another_thread(self, monkeypatch) -> None:
        """A source driven from a thread of its own (a native binding) tells
        its end there: the agent takes the stop on its loop, the only place
        its asyncio.Event may be set."""
        kit, deleted, _, agent = self._agent_and_a_deleted_community()
        deleted.ended = False
        loop_thread = threading.get_ident()
        stopped_on: list[int] = []
        request_stop = agent._request_stop

        def recorded(cause: BuzzAgentStopCause) -> None:
            stopped_on.append(threading.get_ident())
            request_stop(cause)

        monkeypatch.setattr(agent, "_request_stop", recorded)
        watch_end = deleted._watch_end

        def from_a_thread(listener: Callable[[], None] | None) -> None:
            watch_end(listener)
            if listener is not None:
                threading.Thread(target=listener).start()

        monkeypatch.setattr(deleted, "_watch_end", from_a_thread)
        cause = await asyncio.wait_for(agent.run(), timeout=2)
        assert cause is BuzzAgentStopCause.SOURCE_ENDED
        assert stopped_on == [loop_thread]
        assert kit._closed is True

    async def test_cancel_and_rotate_pass_through_and_shutdown_stays_ours(self) -> None:
        seen: list[str] = []
        kit, source, agent = self._agent(on_owner_command=lambda c, e: seen.append(c))
        source.commands = ["cancel", "rotate", "shutdown"]
        cause = await asyncio.wait_for(agent.run(), timeout=2)
        assert seen == ["cancel", "rotate"]
        assert cause is BuzzAgentStopCause.OWNER_SHUTDOWN

    async def test_takes_over_an_existing_callback_with_a_warning(self, caplog) -> None:
        kit, source, agent = self._agent()
        source.on_owner_command = lambda c, e: None
        source.commands = ["shutdown"]
        with caplog.at_level("WARNING", logger="roomkit.providers.buzz.agent"):
            await asyncio.wait_for(agent.run(), timeout=2)
        assert "takes over on_owner_command" in caplog.text

    async def test_a_failed_startup_still_releases_what_it_started(self) -> None:
        """A source that will not attach must not leave the agent half-alive.

        Two sources on one channel_id: the first attaches, the second raises.
        Everything acquired before that — signal handlers, the inactivity
        reaper, the attached source, the kit itself — has to come back down.
        """

        first, second = _Source(), _Source()
        assert first.channel_id == second.channel_id
        kit = RoomKit()
        agent = BuzzAgent(kit, [first, second], exit_after_inactivity=60)

        loop = asyncio.get_running_loop()
        with pytest.raises(SourceAlreadyAttachedError):
            await asyncio.wait_for(agent.run(), timeout=2)

        def reapers() -> list[asyncio.Task[Any]]:
            return [t for t in asyncio.all_tasks(loop) if "_inactivity_loop" in repr(t.get_coro())]

        # The cancelled reaper ends; one left running fails the wait.
        await until(lambda: not reapers())

        assert kit._closed is True
        # remove_signal_handler returns False when there was nothing to remove.
        for sig in (signal.SIGTERM, signal.SIGINT):
            assert loop.remove_signal_handler(sig) is False
