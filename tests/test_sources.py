"""Tests for event-driven sources."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

import pytest

from roomkit import (
    HookResult,
    HookTrigger,
    InboundMessage,
    RoomKit,
    SourceAlreadyAttachedError,
    SourceNotFoundError,
    TextContent,
)
from roomkit.core.mixins import source_ops
from roomkit.sources.base import (
    BaseSourceProvider,
    EmitCallback,
    SourceHealth,
    SourceProvider,
    SourceStatus,
)
from tests.conference.test_conference_realtime import until
from tests.test_framework import SimpleChannel

if TYPE_CHECKING:
    from roomkit.models.delivery import InboundResult


# =============================================================================
# Test Fixtures: Mock Sources
# =============================================================================


class MockSource(SourceProvider):
    """Simple mock source for testing."""

    def __init__(self, name: str = "mock"):
        self._name = name
        self._status = SourceStatus.STOPPED
        self._started = False
        self._stopped = False
        self._emit: EmitCallback | None = None
        self._messages_to_emit: list[InboundMessage] = []
        self._stop_event = asyncio.Event()

    @property
    def name(self) -> str:
        return self._name

    @property
    def status(self) -> SourceStatus:
        return self._status

    async def start(self, emit: EmitCallback) -> None:
        self._started = True
        self._emit = emit
        self._status = SourceStatus.CONNECTED
        self._stop_event.clear()

        # Emit any queued messages
        for msg in self._messages_to_emit:
            await emit(msg)

        # Wait until stopped
        await self._stop_event.wait()

    async def stop(self) -> None:
        self._stopped = True
        self._status = SourceStatus.STOPPED
        self._stop_event.set()

    def queue_message(self, msg: InboundMessage) -> None:
        """Queue a message to be emitted when started."""
        self._messages_to_emit.append(msg)

    async def emit_message(self, msg: InboundMessage) -> InboundResult:
        """Emit a message directly (must be started)."""
        if self._emit is None:
            raise RuntimeError("Source not started")
        return await self._emit(msg)


class FailingSource(SourceProvider):
    """Source that fails after a delay."""

    def __init__(self, fail_after: float = 0.1, fail_count: int = 1):
        self._fail_after = fail_after
        self._fail_count = fail_count
        self._attempts = 0
        self._status = SourceStatus.STOPPED

    @property
    def name(self) -> str:
        return "failing-source"

    @property
    def status(self) -> SourceStatus:
        return self._status

    async def start(self, emit: EmitCallback) -> None:
        self._attempts += 1
        self._status = SourceStatus.CONNECTED

        await asyncio.sleep(self._fail_after)

        if self._attempts <= self._fail_count:
            self._status = SourceStatus.ERROR
            raise RuntimeError(f"Simulated failure #{self._attempts}")

        # After fail_count, run forever (until stopped)
        self._stop_event = asyncio.Event()
        await self._stop_event.wait()

    async def stop(self) -> None:
        self._status = SourceStatus.STOPPED
        if hasattr(self, "_stop_event"):
            self._stop_event.set()


class CountingSource(BaseSourceProvider):
    """Source using BaseSourceProvider for testing helpers."""

    def __init__(self, message_count: int = 3):
        super().__init__()
        self._message_count = message_count

    @property
    def name(self) -> str:
        return "counting-source"

    async def start(self, emit: EmitCallback) -> None:
        self._reset_stop()
        self._set_status(SourceStatus.CONNECTING)

        await asyncio.sleep(0.01)
        self._set_status(SourceStatus.CONNECTED)

        for i in range(self._message_count):
            if self._should_stop():
                break

            msg = InboundMessage(
                channel_id="counting",
                sender_id="counter",
                content=TextContent(body=f"Message {i + 1}"),
            )
            await emit(msg)
            self._record_message()

            await asyncio.sleep(0.01)

        # Wait until stopped
        while not self._should_stop():
            await asyncio.sleep(0.01)


class _Clock:
    """source_ops' asyncio with its restart sleeps recorded, not waited out:
    the delays a restart waited are what the backoff is. A ``sleep(0)`` is
    a turn of the loop, no restart's wait."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    def __getattr__(self, name: str) -> object:
        return getattr(asyncio, name)

    async def sleep(self, delay: float) -> None:
        if delay:
            self.delays.append(delay)
        await asyncio.sleep(0)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(source_ops, "asyncio", clock)
    return clock


class _Entered:
    """A kit whose inbound processing holds every message until released,
    counting how many an attached source has in flight at once."""

    def __init__(self, kit: RoomKit) -> None:
        self.now = self.most = 0
        self.release = asyncio.Event()
        kit.process_inbound = self._process  # type: ignore[method-assign]

    async def _process(self, message: InboundMessage) -> None:
        self.now += 1
        self.most = max(self.most, self.now)
        await self.release.wait()
        self.now -= 1


class _GatedSource(BaseSourceProvider):
    """Connects once its gate opens, unless told it ``connects`` not, then
    waits to be stopped; ``reconnect`` drops the connection and makes it
    again. ``returned`` is set once start() returns."""

    def __init__(self, *, connects: bool = True, name: str = "gated") -> None:
        super().__init__()
        self.gate = asyncio.Event()
        self.connects = connects
        self.returned = asyncio.Event()
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    async def start(self, emit: EmitCallback) -> None:
        try:
            self._set_status(SourceStatus.CONNECTING)
            await self.gate.wait()
            if self.connects:
                self._set_status(SourceStatus.CONNECTED)
            await self._stop_event.wait()
        finally:
            self.returned.set()

    def reconnect(self) -> None:
        self._set_status(SourceStatus.RECONNECTING)
        self._set_status(SourceStatus.CONNECTED)

    def end(self) -> None:
        """Its connection ends on its own: start() returns, unasked."""
        self._stop_event.set()


class _Runs(BaseSourceProvider):
    """Each start() runs the next of *runs*, then fails: ``connects`` tells
    it connected, then its ERROR; ``connects-silently`` tells it
    connected, then raises, its status left CONNECTED;
    ``connects-from-a-thread`` does so from a thread of its own, raising
    before the kit's loop has run that news; ``fails`` tells its ERROR
    alone; ``errs-then-connects`` tells its ERROR, then that it
    connected, then raises. Once the runs are spent, start() connects and
    waits to be stopped. ``started`` counts the starts."""

    def __init__(self, *runs: str) -> None:
        super().__init__()
        self._runs = list(runs)
        self.started = 0

    @property
    def name(self) -> str:
        return "runs"

    async def start(self, emit: EmitCallback) -> None:
        self.started += 1
        if not self._runs:
            self._set_status(SourceStatus.CONNECTED)
            await self._stop_event.wait()
            return
        run = self._runs.pop(0)
        if run == "connects-from-a-thread":
            telling = threading.Thread(target=self._set_status, args=(SourceStatus.CONNECTED,))
            telling.start()
            telling.join()
        elif run == "errs-then-connects":
            self._set_status(SourceStatus.ERROR, "down")
            self._set_status(SourceStatus.CONNECTED)
        elif run.startswith("connects"):
            self._set_status(SourceStatus.CONNECTED)
        if run in ("connects", "fails"):
            self._set_status(SourceStatus.ERROR, "down")
        raise RuntimeError(f"run {self.started} down")


class _ToldFromAThread(BaseSourceProvider):
    """Tells its connection from a thread of its own, then returns from
    start() before the kit's loop has run that news."""

    @property
    def name(self) -> str:
        return "threaded"

    async def start(self, emit: EmitCallback) -> None:
        telling = threading.Thread(target=self._set_status, args=(SourceStatus.CONNECTED,))
        telling.start()
        telling.join()


class _BareReturns(SourceProvider):
    """A source on the bare interface, which tells the kit no status:
    start() returns at once, or once stopped if it ``waits``. ``started``
    and ``returned`` are set as start() begins and returns."""

    def __init__(self, *, waits: bool = False) -> None:
        self.waits = waits
        self.started, self.returned = asyncio.Event(), asyncio.Event()
        self._stopped = asyncio.Event()

    @property
    def name(self) -> str:
        return "bare"

    async def start(self, emit: EmitCallback) -> None:
        self.started.set()
        try:
            if self.waits:
                await self._stopped.wait()
        finally:
            self.returned.set()

    async def stop(self) -> None:
        self._stopped.set()


class _FailsOnceStopped(BaseSourceProvider):
    """Connects, calls ``detach`` on its first run when given, then raises
    once stopped, as a run whose connection a stop closed under it would.
    ``starts`` counts its starts."""

    def __init__(self) -> None:
        super().__init__()
        self.detach: Callable[[], Awaitable[None]] | None = None
        self.starts = 0

    @property
    def name(self) -> str:
        return "fails-once-stopped"

    async def start(self, emit: EmitCallback) -> None:
        self.starts += 1
        self._reset_stop()
        self._set_status(SourceStatus.CONNECTED)
        if self.detach is not None and self.starts == 1:
            await self.detach()
        await self._stop_event.wait()
        raise RuntimeError("the connection closed under the run")


class _RestartsItself(BaseSourceProvider):
    """Its first run calls ``restart`` (a detach, then an attach of this
    same object, as a "/restart" command its emit would run), then ends as
    *outcome* says: it ``waits`` to be stopped, ``raises`` as a run whose
    connection the stop closed, ``returns``, or ``ignores`` its stop and
    goes on until it is cut. With *stop_hangs*, its ``stop()`` never
    returns once it stopped the run. ``starts`` counts its starts, ``most``
    the most runs it had at once, ``running`` the runs not over."""

    def __init__(self, outcome: str, *, stop_hangs: bool = False) -> None:
        super().__init__()
        self.outcome = outcome
        self.stop_hangs = stop_hangs
        self.restart: Callable[[], Awaitable[None]] | None = None
        self.starts = self.running = self.most = 0

    @property
    def name(self) -> str:
        return "restarts-itself"

    async def start(self, emit: EmitCallback) -> None:
        self.starts += 1
        self.running += 1
        self.most = max(self.most, self.running)
        try:
            self._reset_stop()
            self._set_status(SourceStatus.CONNECTED)
            if self.starts == 1 and self.restart is not None:
                await self.restart()
                if self.outcome == "raises":
                    raise RuntimeError("the connection closed under the run")
                if self.outcome == "returns":
                    return
                if self.outcome == "ignores":
                    await asyncio.Event().wait()
            await self._stop_event.wait()
        finally:
            self.running -= 1

    async def stop(self) -> None:
        await super().stop()
        if self.stop_hangs:
            await asyncio.Event().wait()


class _Burst(BaseSourceProvider):
    """Emits *count* messages at once, then waits to be stopped."""

    def __init__(self, count: int) -> None:
        super().__init__()
        self._count = count
        self.emitted = asyncio.Event()

    @property
    def name(self) -> str:
        return "burst"

    async def start(self, emit: EmitCallback) -> None:
        self._reset_stop()
        self._set_status(SourceStatus.CONNECTED)
        tasks = [
            asyncio.create_task(
                emit(
                    InboundMessage(
                        channel_id="ch1",
                        sender_id="+15559876543",
                        content=TextContent(body=f"Msg {i}"),
                    )
                )
            )
            for i in range(self._count)
        ]
        await asyncio.gather(*tasks)
        self.emitted.set()
        while not self._should_stop():
            await asyncio.sleep(0.01)


async def _in_flight_at_most(**attach: object) -> int:
    """How many of a burst of 20 messages a source had in flight at once."""
    kit = RoomKit()
    entered = _Entered(kit)
    source = _Burst(20)
    await kit.attach_source("ch1", source, **attach)  # type: ignore[arg-type]
    # Every emit has started or waits on the limit once the loop goes idle.
    await until(lambda: entered.now > 0)
    for _ in range(20):
        await asyncio.sleep(0)
    most = entered.most
    entered.release.set()
    await asyncio.wait_for(source.emitted.wait(), 5)
    await kit.close()
    return most


# =============================================================================
# SourceStatus Tests
# =============================================================================


class TestSourceStatus:
    def test_status_values(self) -> None:
        assert SourceStatus.STOPPED == "stopped"
        assert SourceStatus.CONNECTING == "connecting"
        assert SourceStatus.CONNECTED == "connected"
        assert SourceStatus.RECONNECTING == "reconnecting"
        assert SourceStatus.ERROR == "error"


# =============================================================================
# SourceProvider ABC Tests
# =============================================================================


class TestSourceProviderABC:
    async def test_default_healthcheck(self) -> None:
        source = MockSource()
        health = await source.healthcheck()
        assert isinstance(health, SourceHealth)
        assert health.status == SourceStatus.STOPPED


# =============================================================================
# BaseSourceProvider Tests
# =============================================================================


class TestBaseSourceProvider:
    def test_initial_state(self) -> None:
        source = CountingSource()
        assert source.status == SourceStatus.STOPPED

    async def test_healthcheck_tracks_state(self) -> None:
        source = CountingSource(message_count=2)

        # Before start
        health = await source.healthcheck()
        assert health.status == SourceStatus.STOPPED
        assert health.messages_received == 0

        # Start in background
        task = asyncio.create_task(source.start(lambda m: asyncio.sleep(0)))

        async def received() -> int:
            return (await source.healthcheck()).messages_received

        for _ in range(500):  # both messages emitted
            if await received() == 2:
                break
            await asyncio.sleep(0.005)

        health = await source.healthcheck()
        assert health.status == SourceStatus.CONNECTED
        assert health.messages_received == 2
        assert health.connected_at is not None
        assert health.last_message_at is not None

        # Stop
        await source.stop()
        await task

        health = await source.healthcheck()
        assert health.status == SourceStatus.STOPPED

    def test_set_status_clears_error_on_connected(self) -> None:
        source = CountingSource()
        source._set_status(SourceStatus.ERROR, "test error")
        assert source._error == "test error"

        source._set_status(SourceStatus.CONNECTED)
        assert source._error is None
        assert source._connected_at is not None


# =============================================================================
# RoomKit Integration Tests
# =============================================================================


class TestAttachSource:
    async def test_attach_source_basic(self) -> None:
        kit = RoomKit()
        source = MockSource("test-source")

        await kit.attach_source("test-channel", source)

        assert "test-channel" in kit._sources
        assert kit._sources["test-channel"] is source

        # Cleanup
        await kit.close()

    async def test_attach_source_starts_source(self) -> None:
        kit = RoomKit()
        source = MockSource()

        await kit.attach_source("ch1", source)
        await until(lambda: source._started)

        assert source._started is True
        assert source.status == SourceStatus.CONNECTED

        await kit.close()

    async def test_attach_source_already_attached_raises(self) -> None:
        kit = RoomKit()
        source1 = MockSource("source1")
        source2 = MockSource("source2")

        await kit.attach_source("ch1", source1)

        with pytest.raises(SourceAlreadyAttachedError):
            await kit.attach_source("ch1", source2)

        await kit.close()

    async def test_attach_multiple_sources(self) -> None:
        kit = RoomKit()
        source1 = MockSource("source1")
        source2 = MockSource("source2")

        await kit.attach_source("ch1", source1)
        await kit.attach_source("ch2", source2)

        assert len(kit._sources) == 2
        assert "ch1" in kit._sources
        assert "ch2" in kit._sources

        await kit.close()


class TestDetachSource:
    async def test_detach_source_basic(self) -> None:
        kit = RoomKit()
        source = MockSource()

        await kit.attach_source("ch1", source)
        await until(lambda: source._started)

        await kit.detach_source("ch1")

        assert "ch1" not in kit._sources
        assert source._stopped is True

    async def test_detach_source_not_found_raises(self) -> None:
        kit = RoomKit()

        with pytest.raises(SourceNotFoundError):
            await kit.detach_source("nonexistent")

    async def test_detach_source_stops_task(self) -> None:
        kit = RoomKit()
        source = MockSource()

        await kit.attach_source("ch1", source)
        task = kit._source_tasks["ch1"]
        assert not task.done()

        await kit.detach_source("ch1")

        # Task should be cancelled
        assert task.done()

    @pytest.mark.parametrize("detacher", ["another-task", "its-own-run"])
    async def test_a_run_that_fails_as_its_detach_stops_it_is_no_failure(
        self, detacher: str, clock: _Clock, caplog: pytest.LogCaptureFixture
    ) -> None:
        # RMK-2507: a source's start() raises once its detach stopped it,
        # the detach called from another task or from the run itself (a
        # "/stop" command its emit runs). The source is detached, not
        # failed: no source_error, no ERROR logged or listed, no restart,
        # and its run over by the time the kit's close returned.
        kit = RoomKit()
        source = _FailsOnceStopped()
        events: list[str] = []

        async def detach_once_connected() -> None:
            await until(lambda: "connected" in events)
            await kit.detach_source("ch1")

        if detacher == "its-own-run":
            source.detach = detach_once_connected
        for name in ("attached", "connected", "disconnected", "detached", "error"):

            @kit.on(f"source_{name}")
            async def record(event) -> None:
                events.append(event.type.removeprefix("source_"))

        try:
            await kit.attach_source("ch1", source, restart_delay=0.01)
            run = kit._source_tasks["ch1"]
            await until(lambda: "connected" in events)
            if detacher == "another-task":
                await kit.detach_source("ch1")
            await until(lambda: "detached" in events)
            for _ in range(20):
                await asyncio.sleep(0)
        finally:
            await kit.close()

        assert events == ["attached", "connected", "disconnected", "detached"]
        assert (source.starts, source.status, clock.delays) == (1, SourceStatus.STOPPED, [])
        assert run.done()
        assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []

    @pytest.mark.parametrize("outcome", ["waits", "raises", "returns"])
    async def test_a_source_attached_again_from_its_own_run_is_run_once(
        self, outcome: str, clock: _Clock
    ) -> None:
        # RMK-2514: a source's run detaches it, then attaches the same
        # object again (a "/restart" command its emit runs). The old run
        # is over with the detach, whatever it does next, and the new
        # attachment's run starts once it ended: the source runs once at a
        # time, stays attached and listed, and no failure is reported. The
        # kit took the old run for the new attachment's: the new run's
        # start re-armed the stop the old one waited on, both running until
        # the close ("waits"); the old run's failure was reported and
        # restarted ("raises"); the old run's return let the new attachment
        # go, its run outliving the close ("returns").
        kit = RoomKit()
        source = _RestartsItself(outcome)
        events: list[str] = []

        async def restart() -> None:
            await until(lambda: "connected" in events)
            await kit.detach_source("ch1")
            await kit.attach_source("ch1", source, restart_delay=0.01)

        source.restart = restart
        for name in ("attached", "connected", "disconnected", "detached", "error"):

            @kit.on(f"source_{name}")
            async def record(event) -> None:
                events.append(event.type.removeprefix("source_"))

        try:
            await kit.attach_source("ch1", source, restart_delay=0.01)
            first = kit._source_tasks["ch1"]
            await until(lambda: source.starts >= 2)
            for _ in range(50):
                await asyncio.sleep(0)
            second = kit._source_tasks.get("ch1")
            listed, seen = kit.list_sources(), list(events)
        finally:
            await kit.close()

        assert seen == [
            "attached",
            "connected",
            "disconnected",
            "detached",
            "attached",
            "connected",
        ]
        assert (listed, source.starts, source.most, clock.delays) == (
            {"ch1": SourceStatus.CONNECTED},
            2,
            1,
            [],
        )
        assert first.done() and second is not None and second.done()


class TestKitSourceHealth:
    async def test_source_health_returns_health(self) -> None:
        kit = RoomKit()
        source = MockSource()

        await kit.attach_source("ch1", source)
        await until(lambda: source._started)

        health = await kit.source_health("ch1")
        assert health is not None
        assert health.status == SourceStatus.CONNECTED

        await kit.close()

    async def test_source_health_not_found_returns_none(self) -> None:
        kit = RoomKit()

        health = await kit.source_health("nonexistent")
        assert health is None


class TestListSources:
    async def test_list_sources_empty(self) -> None:
        kit = RoomKit()
        sources = kit.list_sources()
        assert sources == {}

    async def test_list_sources_with_sources(self) -> None:
        kit = RoomKit()
        source1 = MockSource()
        source2 = MockSource()

        await kit.attach_source("ch1", source1)
        await kit.attach_source("ch2", source2)
        await until(lambda: source1._started and source2._started)

        sources = kit.list_sources()
        assert len(sources) == 2
        assert sources["ch1"] == SourceStatus.CONNECTED
        assert sources["ch2"] == SourceStatus.CONNECTED

        await kit.close()


class TestSourceClose:
    async def test_a_run_detached_from_its_own_code_is_cut_by_the_close(self) -> None:
        # RMK-2548: a source's run detaches the source (a "/stop" command
        # its emit runs), then goes on, its stop ignored. A detach cannot
        # end the run it is called from, and the kit no longer holds that
        # run among its sources: its close neither waited for it nor cut
        # it, and the run outlived the close. The close gives it the grace,
        # then cuts it.
        kit = RoomKit(close_grace=0.05)
        source = _RestartsItself("ignores")

        async def detach() -> None:
            await kit.detach_source("ch1")

        source.restart = detach
        try:
            await kit.attach_source("ch1", source)
            run = kit._source_tasks["ch1"]
            await until(lambda: "ch1" not in kit.list_sources())
        finally:
            await kit.close()

        assert (run.done(), source.running) == (True, 0)

    @pytest.mark.parametrize("detacher", ["the-close", "its-own-run"])
    async def test_a_detach_cut_as_its_stop_hangs_still_tells_the_detach(
        self, detacher: str
    ) -> None:
        # RMK-2548: a source whose stop() never returns is detached, by the
        # close or from its own run, and the close cuts that detach at its
        # grace. Its end is told whole within the close's unwind:
        # source_disconnected, then source_detached. The close cut the
        # end's own task as it was told, after source_disconnected, and
        # source_detached never came (RFC §8.2).
        kit = RoomKit(close_grace=0.05)
        source = _RestartsItself("waits", stop_hangs=True)
        events: list[str] = []

        async def detach() -> None:
            await until(lambda: "connected" in events)
            await kit.detach_source("ch1")

        if detacher == "its-own-run":
            source.restart = detach
        for name in ("attached", "connected", "disconnected", "detached", "error"):

            @kit.on(f"source_{name}")
            async def record(event) -> None:
                events.append(event.type.removeprefix("source_"))

        try:
            await kit.attach_source("ch1", source)
            run = kit._source_tasks["ch1"]
            await until(lambda: "connected" in events)
            if detacher == "its-own-run":
                await until(lambda: "ch1" not in kit.list_sources())
        finally:
            await kit.close()

        assert events == ["attached", "connected", "disconnected", "detached"]
        assert (run.done(), source.running) == (True, 0)

    async def test_close_stops_all_sources(self) -> None:
        kit = RoomKit()
        source1 = MockSource("s1")
        source2 = MockSource("s2")

        await kit.attach_source("ch1", source1)
        await kit.attach_source("ch2", source2)
        await until(lambda: source1._started and source2._started)

        await kit.close()

        assert source1._stopped is True
        assert source2._stopped is True
        assert len(kit._sources) == 0

    async def test_context_manager_closes_sources(self) -> None:
        source = MockSource()

        async with RoomKit() as kit:
            await kit.attach_source("ch1", source)
            await until(lambda: source._started)

        assert source._stopped is True

    @pytest.mark.parametrize("steps", range(4))
    async def test_a_source_that_ends_as_the_close_begins_is_ended_once(
        self, steps: int, caplog: pytest.LogCaptureFixture
    ) -> None:
        # RMK-2507: a source's start() returns on its own *steps* turns of
        # the loop after the kit's close began, before or after the close's
        # detach of it runs: the source ends once, with no failure logged.
        kit = RoomKit()
        source = _GatedSource()
        source.gate.set()
        events: list[str] = []
        for name in ("attached", "connected", "disconnected", "detached"):

            @kit.on(f"source_{name}")
            async def record(event) -> None:
                events.append(event.type.removeprefix("source_"))

        await kit.attach_source("ch1", source)
        await until(lambda: "connected" in events)

        async def end_later() -> None:
            for _ in range(steps):
                await asyncio.sleep(0)
            source.end()

        ending = asyncio.create_task(end_later())
        await kit.close()
        await ending

        assert events == ["attached", "connected", "disconnected", "detached"]
        assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []


class TestSourceAutoRestart:
    async def test_auto_restart_on_failure(self, clock: _Clock) -> None:
        kit = RoomKit()
        source = FailingSource(fail_after=0, fail_count=2)

        await kit.attach_source(
            "ch1",
            source,
            auto_restart=True,
            restart_delay=0.05,
        )

        # Wait for the failures and the restarts: on a condition, since a fixed
        # sleep leaves too few attempts when the machine is loaded.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 5.0
        while source._attempts < 3 and loop.time() < deadline:
            await asyncio.sleep(0.01)

        # Should have attempted 3 times (2 failures + 1 success)
        assert source._attempts >= 3

        await kit.close()

    async def test_no_restart_when_disabled(self) -> None:
        kit = RoomKit()
        source = FailingSource(fail_after=0, fail_count=10)

        await kit.attach_source("ch1", source, auto_restart=False)

        # The runner ends on the failure: no restart can come after it.
        await asyncio.wait({kit._source_tasks["ch1"]}, timeout=5)

        # Should have only attempted once
        assert source._attempts == 1

        # Task should be done (failed)
        assert kit._source_tasks["ch1"].done()

        await kit.close()


class TestSourceMessageEmission:
    async def test_emitted_messages_reach_process_inbound(self) -> None:
        from roomkit import SMSChannel
        from roomkit.providers.sms.mock import MockSMSProvider

        kit = RoomKit()
        source = MockSource()
        received_events: list = []

        # Register the channel
        provider = MockSMSProvider()
        channel = SMSChannel("ch1", provider=provider)
        kit.register_channel(channel)

        # Create a room and bind the channel
        await kit.create_room("test-room")
        await kit.attach_channel(
            room_id="test-room",
            channel_id="ch1",
            metadata={"phone_number": "+15551234567"},
        )

        # Track inbound messages via hook
        @kit.hook(
            trigger="before_broadcast",
            execution="sync",
        )
        async def track_message(event, context):
            received_events.append(event)
            from roomkit.models.hook import HookResult

            return HookResult.allow()

        # Queue a message
        msg = InboundMessage(
            channel_id="ch1",
            sender_id="+15559876543",
            content=TextContent(body="Hello from source"),
        )
        source.queue_message(msg)

        await kit.attach_source("ch1", source)
        await until(lambda: bool(received_events))

        # Message should have been processed
        assert len(received_events) >= 1
        assert received_events[0].content.body == "Hello from source"

        await kit.close()


# =============================================================================
# Framework Events Tests
# =============================================================================


class TestSourceFrameworkEvents:
    async def test_source_attached_event(self) -> None:
        kit = RoomKit()
        source = MockSource("my-source")
        events: list[dict] = []

        @kit.on("source_attached")
        async def on_attached(event):
            events.append({"type": "attached", "data": event.data})

        await kit.attach_source("ch1", source)

        assert len(events) == 1
        assert events[0]["data"]["source_name"] == "my-source"

        await kit.close()

    async def test_each_connection_is_announced_then_its_end(self) -> None:
        # RFC §8.2: source_connected is the source connected, not attached.
        # A source that never connects is never announced connected; one
        # that drops its connection and connects again while attached is
        # announced disconnected, then connected (RMK-2195).
        kit = RoomKit()
        source = _GatedSource()
        events: list[tuple[str, str | None, dict]] = []

        for name in ("source_attached", "source_connected", "source_disconnected"):

            @kit.on(name)
            async def record(event) -> None:
                events.append((event.type, event.channel_id, event.data))

        try:
            await kit.attach_source("ch1", source)
            await until(lambda: source.status is SourceStatus.CONNECTING)
            await asyncio.sleep(0)
            assert [name for name, _, _ in events] == ["source_attached"]

            source.gate.set()
            await until(lambda: len(events) == 2)
            source.reconnect()
            await until(lambda: len(events) == 4)
            data = {"source_name": "gated"}
            connected = ("source_connected", "ch1", data)
            disconnected = ("source_disconnected", "ch1", data)
            assert events[1:] == [connected, disconnected, connected]

            # The detach ends the connection; detached, the source is no
            # news of this kit's.
            await kit.detach_source("ch1")
            source.reconnect()
            await until(lambda: len(events) == 5)
            for _ in range(5):
                await asyncio.sleep(0)
            assert events[4:] == [disconnected]
        finally:
            await kit.close()

    @pytest.mark.parametrize("run", ["connects", "connects-silently", "connects-from-a-thread"])
    async def test_a_failure_ends_the_connection_before_its_error(
        self, run: str, clock: _Clock
    ) -> None:
        # A start() that raises ends the connection announced, whether the
        # source told its ERROR first or not, or told its connection from a
        # thread just before: source_disconnected comes before
        # source_error, and the restart's connection is announced again
        # (RMK-2195).
        kit = RoomKit()
        source = _Runs(run)
        events: list[str] = []
        for name in ("connected", "disconnected", "error", "detached"):

            @kit.on(f"source_{name}")
            async def record(event) -> None:
                events.append(event.type.removeprefix("source_"))

        try:
            await kit.attach_source("ch1", source, restart_delay=0.01)
            await until(lambda: events.count("connected") == 2)
        finally:
            await kit.close()

        assert events == [
            "connected",
            "disconnected",
            "error",
            "connected",
            "disconnected",
            "detached",
        ]

    @pytest.mark.parametrize(
        ("runs", "listed"),
        [
            # Runs that told no ERROR: the kit sets it, with each failure's
            # text, the first run's connection left CONNECTED included.
            (
                ("connects-silently", "raises"),
                [("disconnected", "run 1 down"), ("error", "run 1 down"), ("error", "run 2 down")],
            ),
            # Runs whose last status told is their own ERROR keep its message.
            (
                ("connects", "fails"),
                [("disconnected", "down"), ("error", "down"), ("error", "down")],
            ),
            # An ERROR the run told before it connected is no longer its
            # status: the kit sets its own.
            (
                ("errs-then-connects", "raises"),
                [("disconnected", "run 1 down"), ("error", "run 1 down"), ("error", "run 2 down")],
            ),
        ],
        ids=["told-none", "told-its-own", "told-error-then-connected"],
    )
    async def test_a_failed_run_lists_its_source_in_error_until_the_next_run(
        self, runs: tuple[str, ...], listed: list[tuple[str, str]], clock: _Clock
    ) -> None:
        # list_sources() and source_health() follow the source_disconnected
        # and source_error the kit announces, through the restart wait, and
        # the next run tells its own status (RMK-2474).
        kit = RoomKit()
        source = _Runs(*runs)
        read: list[tuple[str, SourceStatus, str | None]] = []

        @kit.on("source_disconnected")
        @kit.on("source_error")
        async def read_the_status(event) -> None:
            health = await kit.source_health("ch1")
            assert health is not None
            read.append(
                (event.type.removeprefix("source_"), kit.list_sources()["ch1"], health.error)
            )

        try:
            await kit.attach_source("ch1", source, auto_restart=True, restart_delay=0.01)
            await until(lambda: source.started == 3 and source.status is SourceStatus.CONNECTED)
            health = await kit.source_health("ch1")
        finally:
            await kit.close()

        assert read == [(kind, SourceStatus.ERROR, error) for kind, error in listed]
        assert health is not None
        assert (health.status, health.error) == (SourceStatus.CONNECTED, None)

    @pytest.mark.parametrize(
        ("story", "told"),
        [
            # The close's detach tells the end of a source still attached.
            ("connects", ["attached: end", "connected", "disconnected", "detached"]),
            ("connects-and-ends", ["attached: end", "connected", "disconnected", "detached"]),
            ("ends-unconnected", ["attached: end", "detached"]),
            # A connection the detach cut short is no news; its end is.
            ("connects-then-detached", ["attached: end", "detached"]),
            # A source on the bare interface tells no connection.
            ("bare-ends", ["attached: end", "detached"]),
            ("bare-then-detached", ["attached: end", "detached"]),
        ],
    )
    async def test_a_source_s_news_waits_for_the_attachment_s_handlers(
        self, story: str, told: list[str]
    ) -> None:
        # The source connects, connects and ends, ends without having
        # connected, or connects and is detached from another task
        # (RMK-2395), while a source_attached handler is suspended: its
        # news and its end reach the handlers once the attachment has, a
        # disconnection after its connection, and only for a source that
        # was announced connected. A source on the bare interface, which
        # tells no connection, ends after its attachment all the same.
        kit = RoomKit()
        source: _GatedSource | _BareReturns
        if story.startswith("bare"):
            source = _BareReturns(waits=story == "bare-then-detached")
        else:
            source = _GatedSource(connects=story != "ends-unconnected")
            source.gate.set()
            if story in ("connects-and-ends", "ends-unconnected"):
                source.end()
        handler_may_end = asyncio.Event()
        events: list[str] = []

        @kit.on("source_attached")
        async def attached(event) -> None:
            events.append("attached: begin")
            await handler_may_end.wait()
            events.append("attached: end")

        for name in ("source_connected", "source_disconnected", "source_detached"):

            @kit.on(name)
            async def record(event) -> None:
                events.append(event.type.removeprefix("source_"))

        try:
            attaching = asyncio.create_task(kit.attach_source("ch1", source))
            if story.startswith("connects"):
                await until(lambda: source.status is SourceStatus.CONNECTED)
            elif isinstance(source, _BareReturns) and source.waits:
                await asyncio.wait_for(source.started.wait(), 1)
            else:
                await asyncio.wait_for(source.returned.wait(), 1)
            await asyncio.sleep(0)
            assert events == ["attached: begin"]
            if story.endswith("then-detached"):
                await kit.detach_source("ch1")
            # An end that did not wait for the attachment is told meanwhile.
            for _ in range(20):
                await asyncio.sleep(0)
            handler_may_end.set()
            await attaching
            await until(lambda: ("connected" if story == "connects" else "detached") in events)
            # News still waiting runs before the close, whose own guard
            # would hide a connection the detach failed to drop.
            for _ in range(5):
                await asyncio.sleep(0)
        finally:
            await kit.close()

        assert events == ["attached: begin", *told]

    @pytest.mark.parametrize("kind", ["base", "bare"])
    async def test_a_close_from_the_attachment_s_handler_tells_the_end(self, kind: str) -> None:
        # A source whose start() returns at once ends while a
        # source_attached handler closes the kit: its end, which waits for
        # the attachment's handlers, waits for none the close is called
        # from, and the close does not wait out its grace for it (RMK-2195).
        kit = RoomKit(close_grace=5.0)
        source: _GatedSource | _BareReturns
        if kind == "bare":
            source = _BareReturns()
        else:
            source = _GatedSource()
            source.gate.set()
            source.end()
        events: list[str] = []

        @kit.on("source_attached")
        async def close_it(event) -> None:
            await asyncio.wait_for(source.returned.wait(), 1)
            # An end that did not wait for the attachment is told meanwhile.
            for _ in range(20):
                await asyncio.sleep(0)
            events.append("attached")
            await kit.close()
            events.append("closed")

        @kit.on("source_detached")
        async def detached(event) -> None:
            events.append("detached")

        await asyncio.wait_for(kit.attach_source("ch1", source), 1)

        assert events == ["attached", "detached", "closed"]

    async def test_a_source_attached_again_is_announced_after_the_end_before_it(self) -> None:
        # A source is detached while a slow source_connected handler still
        # hears its connection, and another is attached to its channel at
        # once: the attach returns without waiting, and the channel reads
        # the first source's end before the second's attachment (RMK-2195).
        kit = RoomKit()
        first, second = _GatedSource(), _GatedSource()
        first.gate.set()
        second.gate.set()
        entered, release = asyncio.Event(), asyncio.Event()
        events: list[str] = []

        @kit.on("source_connected")
        async def slow(event) -> None:
            if not release.is_set():
                entered.set()
                await release.wait()

        for name in ("attached", "connected", "disconnected", "detached"):

            @kit.on(f"source_{name}")
            async def record(event) -> None:
                events.append(event.type.removeprefix("source_"))

        try:
            await kit.attach_source("ch1", first)
            await asyncio.wait_for(entered.wait(), 1)
            await asyncio.wait_for(kit.detach_source("ch1"), 1)
            await asyncio.wait_for(kit.attach_source("ch1", second), 1)
            for _ in range(20):
                await asyncio.sleep(0)
            assert events == ["attached"]
            release.set()
            await until(lambda: events.count("connected") == 2)
        finally:
            await kit.close()

        first_source = ["attached", "connected", "disconnected", "detached"]
        assert events == first_source * 2

    async def test_a_source_attached_from_the_news_of_the_one_before_is_announced_at_once(
        self,
    ) -> None:
        # A source_connected handler of the source on a channel detaches it
        # and attaches another there: the first source's end waits for that
        # handler, and the second's attachment, which would follow that
        # end, is told at once, as a close() from there goes on, so the
        # handler may wait for the second source's own news (RMK-2195).
        kit = RoomKit()
        first, second = _GatedSource(), _GatedSource()
        first.gate.set()
        second.gate.set()
        second_connected = asyncio.Event()
        events: list[str] = []

        @kit.on("source_connected")
        async def replace(event) -> None:
            if events.count("attached") == 2:  # the second source's
                second_connected.set()
                return
            await kit.detach_source("ch1")
            await asyncio.wait_for(kit.attach_source("ch1", second), 1)
            await asyncio.wait_for(second_connected.wait(), 1)
            events.append("replaced")

        for name in ("attached", "detached"):

            @kit.on(f"source_{name}")
            async def record(event) -> None:
                events.append(event.type.removeprefix("source_"))

        try:
            await kit.attach_source("ch1", first)
            await until(lambda: "detached" in events)
        finally:
            await kit.close()

        assert events == ["attached", "attached", "replaced", "detached", "detached"]

    @pytest.mark.parametrize(
        ("news", "told"),
        [
            (
                "detached",
                ["A:attached", "A:detached", "close", "B:attached", "B:detached", "closed"],
            ),
            (
                "connected",
                [
                    *("A:attached", "close", "A:disconnected", "B:attached"),
                    *("A:detached", "B:detached", "closed"),
                ],
            ),
        ],
    )
    async def test_a_close_from_the_news_an_attachment_follows_waits_for_neither(
        self, news: str, told: list[str]
    ) -> None:
        # A handler of the first source's source_detached, or of its
        # source_connected, closes the kit while a source attached to its
        # channel since waits to be announced after that source's end: the
        # attachment is told during the close, which does not wait out its
        # grace, and before the first source's source_detached when that
        # source's source_connected closed the kit (RK-8.2-016; RMK-2195).
        kit = RoomKit(close_grace=5.0)
        first = _GatedSource(connects=news == "connected", name="A")
        second = _GatedSource(connects=False, name="B")
        first.gate.set()
        entered, reattached = asyncio.Event(), asyncio.Event()
        events: list[str] = []

        for name in ("attached", "disconnected", "detached"):

            @kit.on(f"source_{name}")
            async def record(event) -> None:
                source = event.data["source_name"]
                events.append(f"{source}:{event.type.removeprefix('source_')}")

        @kit.on(f"source_{news}")
        async def close_it(event) -> None:
            if not entered.is_set():
                entered.set()
                await reattached.wait()
                events.append("close")
                await kit.close()
                events.append("closed")

        await kit.attach_source("ch1", first)
        if news == "connected":
            await entered.wait()
        await kit.detach_source("ch1")
        await asyncio.wait_for(kit.attach_source("ch1", second), 1)
        reattached.set()
        await until(lambda: "closed" in events, timeout=1)

        assert events == told

    @pytest.mark.parametrize("held", ["nothing", "the-app-s-lock"])
    async def test_a_detach_tells_its_end_after_the_connection_being_told(self, held: str) -> None:
        # A detach while a slow source_connected handler runs returns once
        # the source is stopped, without waiting for that handler, which may
        # need what the detacher holds (the app's own lock): the end follows
        # the connection, once it reached every handler (RMK-2195).
        kit = RoomKit()
        source = _GatedSource()
        source.gate.set()
        entered, release = asyncio.Event(), asyncio.Event()
        lock = asyncio.Lock()
        events: list[str] = []

        @kit.on("source_connected")
        async def slow(event) -> None:
            entered.set()
            await release.wait()
            async with lock:
                events.append("handler ends")

        for name in ("attached", "connected", "detached", "disconnected"):

            @kit.on(f"source_{name}")
            async def record(event) -> None:
                events.append(event.type.removeprefix("source_"))

        try:
            await kit.attach_source("ch1", source)
            await asyncio.wait_for(entered.wait(), 1)
            if held == "nothing":
                await asyncio.wait_for(kit.detach_source("ch1"), 1)
                release.set()
            else:
                async with lock:
                    release.set()
                    await asyncio.wait_for(kit.detach_source("ch1"), 1)
            assert source.returned.is_set()
            assert kit.list_sources() == {}
            await until(lambda: "detached" in events)
        finally:
            await kit.close()

        # The handler after the slow one hears the connection before its end.
        assert events == ["attached", "handler ends", "connected", "disconnected", "detached"]

    async def test_a_hook_under_the_room_s_lock_detaches_a_source_whose_news_posts_there(
        self,
    ) -> None:
        # A "/stop" command's BEFORE_BROADCAST hook, run under the room's
        # lock, detaches the source whose source_connected handler posts a
        # notice into that room: neither waits for the other (RMK-2195).
        kit = RoomKit()
        kit.register_channel(SimpleChannel("sms1"))
        room = await kit.create_room(room_id="r1")
        await kit.attach_channel(room.id, "sms1")
        source = _GatedSource()
        source.gate.set()
        entered, command = asyncio.Event(), asyncio.Event()
        events: list[str] = []

        @kit.hook(HookTrigger.BEFORE_BROADCAST)
        async def stop_command(event, ctx) -> HookResult:
            if event.content.body == "/stop":
                command.set()
                await kit.detach_source("ch1")
            return HookResult.allow()

        @kit.on("source_connected")
        async def notice(event) -> None:
            events.append("connected")
            entered.set()
            await command.wait()
            await kit.send_event(room.id, "sms1", TextContent(body="connected"))
            events.append("notice posted")

        for name in ("detached", "disconnected"):

            @kit.on(f"source_{name}")
            async def record(event) -> None:
                events.append(event.type.removeprefix("source_"))

        try:
            await kit.attach_source("ch1", source)
            await asyncio.wait_for(entered.wait(), 1)
            sent = kit.send_event(room.id, "sms1", TextContent(body="/stop"))
            await asyncio.wait_for(sent, 1)
            await until(lambda: "detached" in events)
        finally:
            await kit.close()

        assert events == ["connected", "notice posted", "disconnected", "detached"]

    @pytest.mark.parametrize("cut", ["cancelled", "stop-raises"])
    async def test_a_detach_cut_in_its_stop_still_tells_the_end(self, cut: str) -> None:
        # A detacher cancelled while the source's stop() runs, or a stop()
        # that raises, leaves the source detached: its end is told all the
        # same (RMK-2195).
        kit = RoomKit()
        source = _GatedSource()
        source.gate.set()
        stopping = asyncio.Event()

        async def stop() -> None:
            stopping.set()
            if cut == "stop-raises":
                raise RuntimeError("stop failed")
            await asyncio.Event().wait()

        source.stop = stop  # type: ignore[method-assign]
        events: list[str] = []
        for name in ("connected", "detached", "disconnected"):

            @kit.on(f"source_{name}")
            async def record(event) -> None:
                events.append(event.type.removeprefix("source_"))

        try:
            await kit.attach_source("ch1", source)
            await until(lambda: events == ["connected"])
            detaching = asyncio.create_task(kit.detach_source("ch1"))
            await asyncio.wait_for(stopping.wait(), 1)
            if cut == "cancelled":
                detaching.cancel()
            with pytest.raises(asyncio.CancelledError if cut == "cancelled" else RuntimeError):
                await asyncio.wait_for(detaching, 1)
            await until(lambda: "detached" in events)
            assert kit.list_sources() == {}
        finally:
            await kit.close()

        assert events == ["connected", "disconnected", "detached"]

    @pytest.mark.parametrize("call", ["detach", "close"])
    @pytest.mark.parametrize(
        ("handler", "told"),
        [
            # The connection waits for the attachment's handler: no news.
            ("source_attached", ["attached", "detached"]),
            ("source_connected", ["connected", "disconnected", "detached"]),
        ],
        ids=["attached", "connected"],
    )
    async def test_a_detach_from_a_source_handler_waits_on_no_news_it_holds(
        self, handler: str, told: list[str], call: str
    ) -> None:
        # A detach, or the close, called from a handler of the source's
        # attachment or of its connection ends (RMK-2195): the source's end
        # follows the news, or, the close called from under that news, does
        # not wait for it.
        kit = RoomKit(close_grace=0.5)
        source = _GatedSource()
        source.gate.set()
        events: list[str] = []

        @kit.on(handler)
        async def end_it(event) -> None:
            if handler == "source_attached":
                await until(lambda: source.status is SourceStatus.CONNECTED)
            events.append(event.type.removeprefix("source_"))
            if call == "detach":
                await kit.detach_source("ch1")
            else:
                await kit.close()

        for name in ("connected", "detached", "disconnected"):
            if f"source_{name}" != handler:

                @kit.on(f"source_{name}")
                async def record(event) -> None:
                    events.append(event.type.removeprefix("source_"))

        try:
            await asyncio.wait_for(kit.attach_source("ch1", source), 1)
            await until(lambda: "detached" in events, timeout=1)
            for _ in range(5):
                await asyncio.sleep(0)
        finally:
            await asyncio.wait_for(kit.close(), 1)

        assert events == told

    @pytest.mark.parametrize(
        ("detaches", "call"),
        [
            # b's connection is still being told: b's end follows it.
            ({"a": "b"}, "detach"),
            ({"a": "b", "b": "a"}, "detach"),
            ({"a": "b", "b": "a"}, "close"),
            ({"a": "b", "b": "c", "c": "a"}, "detach"),
        ],
        ids=["chain", "pair", "pair-close", "ring"],
    )
    async def test_sources_whose_handlers_detach_one_another_never_wait_on_themselves(
        self, detaches: dict[str, str], call: str
    ) -> None:
        # The source_connected handlers of several sources run at once, and
        # each detaches the next source, or closes the kit. No detach waits
        # for the news being told, so none waits on itself: every
        # connection is ended once, after it reached every handler, or, the
        # close called from under it, during it (RMK-2195).
        kit = RoomKit(close_grace=0.5)
        sources = {name: _GatedSource() for name in sorted({*detaches, *detaches.values()})}
        entered: set[str] = set()
        ended: list[str] = []
        events: list[str] = []

        @kit.on("source_connected")
        async def detach_the_next(event) -> None:
            name = event.channel_id
            events.append(f"{name}: connected")
            entered.add(name)
            await until(lambda: len(entered) == len(sources), timeout=1)
            if name not in detaches:
                # Detached meanwhile: its end waits for this handler.
                await asyncio.wait_for(sources[name].returned.wait(), 1)
                for _ in range(20):
                    await asyncio.sleep(0)
                events.append(f"{name}: handler ends")
            elif call == "detach":
                await kit.detach_source(detaches[name])
            else:
                await kit.close()
            ended.append(name)

        for kind in ("detached", "disconnected"):

            @kit.on(f"source_{kind}")
            async def record(event) -> None:
                events.append(f"{event.channel_id}: {event.type.removeprefix('source_')}")

        try:
            for name, source in sources.items():
                source.gate.set()
                await kit.attach_source(name, source)
            await until(lambda: len(ended) == len(sources), timeout=1)
        finally:
            await asyncio.wait_for(kit.close(), 1)

        for name in sources:
            told = [event.partition(": ")[2] for event in events if event.startswith(name)]
            expected = ["connected", "disconnected", "detached"]
            if name not in detaches:
                expected.insert(1, "handler ends")
            assert told == expected, events

    @pytest.mark.parametrize(
        ("when", "told"),
        [("as-it-ends", ["connected", "disconnected"]), ("after-it-left", [])],
    )
    async def test_a_connection_a_thread_tells_is_news_until_the_source_left(
        self, when: str, told: list[str]
    ) -> None:
        # A source may tell its status from a thread, whose news reaches the
        # kit's loop later (RMK-2395): a connection told as start() returns
        # is announced, then the end; once the source has ended on its own
        # and left the kit, a connection told that late is no news.
        kit = RoomKit()
        events: list[str] = []
        for name in ("source_connected", "source_disconnected"):

            @kit.on(name)
            async def record(event) -> None:
                events.append(event.type.removeprefix("source_"))

        try:
            if when == "as-it-ends":
                await kit.attach_source("ch1", _ToldFromAThread())
                await until(lambda: len(events) == 2)
            else:
                source = _GatedSource(connects=False)
                source.gate.set()
                await kit.attach_source("ch1", source)
                listener = source._status_listener
                assert listener is not None
                source.end()
                await asyncio.wait_for(source.returned.wait(), 1)
                await until(lambda: kit.list_sources() == {})
                await asyncio.to_thread(listener, SourceStatus.CONNECTED)
        finally:
            await kit.close()

        assert events == told

    @pytest.mark.parametrize("end", ["its-own", "detach"])
    async def test_a_source_on_the_bare_interface_is_announced_neither_way(self, end: str) -> None:
        # The kit hears no status of a source on the bare SourceProvider
        # interface: one that connects and ends, on its own (RMK-2395) or
        # detached (RMK-2195), is announced neither connected nor
        # disconnected, only detached.
        kit = RoomKit()
        source = MockSource()
        events: list[str] = []
        for name in ("source_connected", "source_disconnected", "source_detached"):

            @kit.on(name)
            async def record(event) -> None:
                events.append(event.type.removeprefix("source_"))

        try:
            await kit.attach_source("ch1", source)
            await until(lambda: source.status is SourceStatus.CONNECTED)
            if end == "its-own":
                source._stop_event.set()
                await until(lambda: events == ["detached"])
            else:
                await kit.detach_source("ch1")
        finally:
            await kit.close()

        assert events == ["detached"]

    @pytest.mark.parametrize("news", ["connected", "disconnected", "detach"])
    async def test_a_source_s_news_still_told_at_the_close_is_cut_after_the_grace(
        self, news: str
    ) -> None:
        # The kit tells a source's connection, and its own end (RMK-2395), as
        # its running work: the close gives a handler still running its
        # grace, then cuts it (RFC §12.10.4), and the end queued after that
        # news, the close's detach or an earlier one (RMK-2195), with it.
        kit = RoomKit(close_grace=0.01)
        source = _GatedSource()
        source.gate.set()
        if news == "disconnected":
            source.end()
        entered = asyncio.Event()
        outcome: list[str] = []

        @kit.on("source_disconnected" if news == "disconnected" else "source_connected")
        async def slow(event) -> None:
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                outcome.append("cut")
                raise

        @kit.on("source_detached")
        async def detached(event) -> None:
            outcome.append("detached")

        await kit.attach_source("ch1", source)
        await asyncio.wait_for(entered.wait(), 1)
        if news == "detach":
            await asyncio.wait_for(kit.detach_source("ch1"), 1)
        await kit.close()

        assert outcome == ["cut"]

    async def test_a_connection_told_from_another_thread_is_announced_on_the_kit_s_loop(
        self,
    ) -> None:
        kit = RoomKit()
        source = _GatedSource()
        source.gate.set()
        threads: list[int] = []

        @kit.on("source_connected")
        async def connected(event) -> None:
            threads.append(threading.get_ident())

        try:
            await kit.attach_source("ch1", source)
            await until(lambda: len(threads) == 1)
            await asyncio.to_thread(source.reconnect)
            await until(lambda: len(threads) == 2)
            assert threads == [threading.get_ident()] * 2
        finally:
            await kit.close()

    async def test_a_source_on_the_bare_interface_is_never_announced_connected(self) -> None:
        # It reports no change of its status: whether it connected is unknown.
        kit = RoomKit()
        source = MockSource("bare")
        events: list[str] = []

        @kit.on("source_connected")
        async def record(event) -> None:
            events.append(event.type)

        try:
            await kit.attach_source("ch1", source)
            await until(lambda: source._started)
            await asyncio.sleep(0)
            assert events == []
        finally:
            await kit.close()

    async def test_source_detached_event(self) -> None:
        kit = RoomKit()
        source = MockSource("my-source")
        events: list[dict] = []

        @kit.on("source_detached")
        async def on_detached(event):
            events.append({"type": "detached", "data": event.data})

        await kit.attach_source("ch1", source)
        await until(lambda: source._started)
        await kit.detach_source("ch1")
        await until(lambda: len(events) == 1)
        await kit.close()

        assert len(events) == 1
        assert events[0]["data"]["source_name"] == "my-source"

    @pytest.mark.parametrize(
        ("end", "expected"),
        [
            ("its_own", ["attached", "connected", "disconnected", "detached"]),
            ("detach", ["attached", "connected", "disconnected", "detached"]),
            ("close", ["attached", "connected", "disconnected", "detached"]),
            # Only a connection announced is announced disconnected (RMK-2195).
            ("its_own-unconnected", ["attached", "detached"]),
            ("detach-unconnected", ["attached", "detached"]),
            ("close-unconnected", ["attached", "detached"]),
        ],
    )
    async def test_source_disconnected_once_however_the_source_ends(
        self, end: str, expected: list[str]
    ) -> None:
        # RFC §8.2 RK-8.2-015: a source whose start() returns on its own has
        # disconnected, and the kit lets it go: it is announced detached
        # after it (RMK-2395); a detach or the kit's close tells it once,
        # the start() they end telling nothing more.
        kit = RoomKit()
        source = _GatedSource(connects="unconnected" not in end)
        events: list[str] = []
        connected, detached = asyncio.Event(), asyncio.Event()
        told = {"source_connected": connected, "source_detached": detached}

        for name in ("source_attached", "source_disconnected", *told):

            @kit.on(name)
            async def record(event) -> None:
                events.append(event.type.removeprefix("source_"))
                if event.type in told:
                    told[event.type].set()

        try:
            await kit.attach_source("ch1", source)
            source.gate.set()
            if source.connects:
                await asyncio.wait_for(connected.wait(), 1)
            else:
                await until(lambda: source.status is SourceStatus.CONNECTING)
            if end.startswith("its_own"):
                source.end()
                await asyncio.wait_for(detached.wait(), 1)
                assert kit.list_sources() == {}
            elif end.startswith("detach"):
                await kit.detach_source("ch1")
        finally:
            await kit.close()

        assert events == expected

    async def test_source_error_event(self) -> None:
        kit = RoomKit()
        source = FailingSource(fail_after=0, fail_count=1)
        events: list[dict] = []

        @kit.on("source_error")
        async def on_error(event):
            events.append({"type": "error", "data": event.data})

        await kit.attach_source("ch1", source, auto_restart=False)
        # The runner ends on the failure, its error event emitted first.
        await asyncio.wait({kit._source_tasks["ch1"]}, timeout=5)

        assert len(events) >= 1
        assert "error" in events[0]["data"]

        await kit.close()


# =============================================================================
# Edge Cases
# =============================================================================


class TestSourceEdgeCases:
    async def test_source_name_used_in_task_name(self) -> None:
        kit = RoomKit()
        source = MockSource("unique-name")

        await kit.attach_source("ch1", source)

        task = kit._source_tasks["ch1"]
        assert "source:ch1" in task.get_name()

        await kit.close()

    async def test_detach_during_start(self) -> None:
        """Detaching while source is starting should work gracefully."""
        kit = RoomKit()

        class SlowStartSource(SourceProvider):
            def __init__(self):
                self._status = SourceStatus.STOPPED

            @property
            def name(self) -> str:
                return "slow"

            @property
            def status(self) -> SourceStatus:
                return self._status

            async def start(self, emit) -> None:
                self._status = SourceStatus.CONNECTING
                await asyncio.sleep(1.0)  # Slow start
                self._status = SourceStatus.CONNECTED

            async def stop(self) -> None:
                self._status = SourceStatus.STOPPED

        source = SlowStartSource()
        await kit.attach_source("ch1", source)

        # Detach immediately (while still connecting)
        await kit.detach_source("ch1")

        assert "ch1" not in kit._sources

    async def test_multiple_attach_detach_cycles(self) -> None:
        """Source can be reattached after detachment."""
        kit = RoomKit()

        for i in range(3):
            source = MockSource(f"source-{i}")
            await kit.attach_source("ch1", source)
            await until(lambda source=source: source._started)

            assert source._started is True

            await kit.detach_source("ch1")
            assert source._stopped is True

        await kit.close()


# =============================================================================
# Exponential Backoff Tests
# =============================================================================


class _AlwaysFails(SourceProvider):
    """A source whose every start fails at once."""

    def __init__(self) -> None:
        self.attempts = 0

    @property
    def name(self) -> str:
        return "always-fails"

    @property
    def status(self) -> SourceStatus:
        return SourceStatus.ERROR

    async def start(self, emit: EmitCallback) -> None:
        self.attempts += 1
        raise RuntimeError(f"Failure {self.attempts}")

    async def stop(self) -> None:
        pass


class TestSourceExponentialBackoff:
    async def test_backoff_doubles_on_each_failure(self, clock: _Clock) -> None:
        """Restart delay should double on each consecutive failure."""
        kit = RoomKit()
        source = _AlwaysFails()
        await kit.attach_source(
            "ch1",
            source,
            auto_restart=True,
            restart_delay=0.05,
            max_restart_delay=1.0,
            max_restart_attempts=4,
        )
        await asyncio.wait({kit._source_tasks["ch1"]}, timeout=5)  # exhausted

        assert source.attempts == 4
        assert clock.delays == [0.05, 0.1, 0.2]
        await kit.close()

    async def test_backoff_caps_at_max_restart_delay(self, clock: _Clock) -> None:
        """Backoff should not exceed max_restart_delay."""
        kit = RoomKit()
        await kit.attach_source(
            "ch1",
            _AlwaysFails(),
            auto_restart=True,
            restart_delay=0.05,
            max_restart_delay=0.1,
            max_restart_attempts=5,
        )
        await asyncio.wait({kit._source_tasks["ch1"]}, timeout=5)

        assert clock.delays == [0.05, 0.1, 0.1, 0.1]
        await kit.close()

    @pytest.mark.parametrize(
        ("runs", "attempts", "delays"),
        [
            (["connects"] * 3, [1, 1, 1], [0.05, 0.05, 0.05]),
            (["connects-silently"] * 3, [1, 1, 1], [0.05, 0.05, 0.05]),
            (["fails", "fails", "connects", "fails"], [1, 2, 1, 2], [0.05, 0.1, 0.05, 0.1]),
        ],
        ids=["connects", "connects-silently", "fails-between"],
    )
    async def test_a_connection_starts_the_restarts_over(
        self, clock: _Clock, runs: list[str], attempts: list[int], delays: list[float]
    ) -> None:
        """A failure after the source told it connected, its status left
        CONNECTED or not, is a first one: its attempt is 1, its wait the
        first, and a source that connects between its failures is never
        given up (RMK-2195). Failures without a connection between them
        count on, their waits doubling."""
        kit = RoomKit()
        source = _Runs(*runs)
        told: list[object] = []

        @kit.on("source_error")
        async def on_error(event) -> None:
            told.append(event.data["attempt"])

        @kit.on("source_exhausted")
        async def on_exhausted(event) -> None:
            told.append("exhausted")

        await kit.attach_source(
            "ch1",
            source,
            restart_delay=0.05,
            max_restart_delay=1.0,
            max_restart_attempts=3,
        )
        try:
            await until(lambda: source.started > len(runs) or "exhausted" in told)
        finally:
            await kit.close()

        assert told == attempts
        assert clock.delays == delays


# =============================================================================
# Max Restart Attempts Tests
# =============================================================================


class TestSourceMaxRestartAttempts:
    async def test_source_exhausted_after_max_attempts(self, clock: _Clock) -> None:
        """Source should stop retrying after max_restart_attempts."""
        kit = RoomKit()
        source = FailingSource(fail_after=0, fail_count=100)  # Always fails

        await kit.attach_source(
            "ch1",
            source,
            auto_restart=True,
            restart_delay=0.02,
            max_restart_attempts=3,
        )
        await asyncio.wait({kit._source_tasks["ch1"]}, timeout=5)

        # Stopped at max attempts, the runner done (exhausted, not running)
        assert source._attempts == 3
        assert kit._source_tasks["ch1"].done()

        await kit.close()

    async def test_source_exhausted_event_emitted(self, clock: _Clock) -> None:
        """source_exhausted framework event should be emitted."""
        kit = RoomKit()
        source = FailingSource(fail_after=0, fail_count=100)
        exhausted_events: list = []

        @kit.on("source_exhausted")
        async def on_exhausted(event):
            exhausted_events.append(event)

        await kit.attach_source(
            "ch1",
            source,
            auto_restart=True,
            restart_delay=0.02,
            max_restart_attempts=2,
        )
        await asyncio.wait({kit._source_tasks["ch1"]}, timeout=5)

        assert len(exhausted_events) == 1
        assert exhausted_events[0].data["source_name"] == "failing-source"
        assert exhausted_events[0].data["attempts"] == 2
        assert "last_error" in exhausted_events[0].data

        await kit.close()

    async def test_unlimited_retries_when_max_is_none(self, clock: _Clock) -> None:
        """With max_restart_attempts=None, retries should be unlimited."""
        kit = RoomKit()
        source = FailingSource(fail_after=0, fail_count=5)  # Fails 5 times

        await kit.attach_source(
            "ch1",
            source,
            auto_restart=True,
            restart_delay=0.02,
            max_restart_attempts=None,  # Unlimited
        )
        # Past its 5 failures, the sixth start runs until stopped.
        await until(lambda: source._attempts == 6)

        assert len(clock.delays) == 5
        await kit.close()


# =============================================================================
# Backpressure Tests
# =============================================================================


class TestSourceBackpressure:
    async def test_max_concurrent_emits_limits_concurrency(self) -> None:
        """max_concurrent_emits should limit concurrent emit() calls."""
        assert await _in_flight_at_most(max_concurrent_emits=3) == 3

    async def test_semaphore_not_created_when_none(self) -> None:
        """With max_concurrent_emits=None, no emit waits on a limit."""
        assert await _in_flight_at_most(max_concurrent_emits=None) == 20

    async def test_default_max_concurrent_emits_is_10(self) -> None:
        """Default max_concurrent_emits should be 10."""
        assert await _in_flight_at_most() == 10
