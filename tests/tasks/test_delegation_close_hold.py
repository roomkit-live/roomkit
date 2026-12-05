"""The kit's close holds a delegation it finds in one of the calls that set
its task up, until the task's end has started, within its grace (RFC §23.3,
§12.10.4)."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from roomkit import HookExecution, HookTrigger, KitClosedError, RoomKit
from roomkit.channels.agent import Agent
from roomkit.models.channel import ChannelBinding
from roomkit.models.delivery import InboundMessage
from roomkit.models.event import RoomEvent, TextContent
from roomkit.providers.ai.mock import MockAIProvider
from roomkit.store.memory import InMemoryStore
from roomkit.tasks import DelegatedTask
from tests.test_framework import SimpleChannel


class _HeldAttach(SimpleChannel):
    """A transport whose attach to a room other than ``r``, a delegation's
    child room, says so, waits for ``go``, then makes ``close_from_here``
    when given."""

    def __init__(self, channel_id: str) -> None:
        super().__init__(channel_id)
        self.inside = asyncio.Event()
        self.go = asyncio.Event()
        self.close_from_here: Callable[[], Awaitable[None]] | None = None

    async def on_room_attached(self, room_id: str, binding: ChannelBinding) -> None:
        if room_id != "r":
            self.inside.set()
            await self.go.wait()
            if self.close_from_here:
                await self.close_from_here()


class _ReleasedStore(InMemoryStore):
    """A store the kit's close releases, as a pool: every call made after
    it fails with the store's own error."""

    def __init__(self) -> None:
        super().__init__()
        self.released = False

    async def close(self) -> None:
        self.released = True

    def __getattribute__(self, name: str) -> Any:
        attribute = super().__getattribute__(name)
        if name.startswith("_") or name == "close" or not inspect.iscoroutinefunction(attribute):
            return attribute
        if not super().__getattribute__("released"):
            return attribute

        async def refused(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError(f"the store is closed: {name}")

        return refused


class _HeldContext(InMemoryStore):
    """A store whose read of the room ``r``'s participants, which a context
    of it reads, says so and waits for ``go`` once ``held`` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.held = False
        self.inside = asyncio.Event()
        self.go = asyncio.Event()

    async def list_participants(self, room_id: str, *args: Any, **kwargs: Any) -> Any:
        if room_id == "r" and self.held:
            self.held = False
            self.inside.set()
            await self.go.wait()
        return await super().list_participants(room_id, *args, **kwargs)


async def _kit(heard: list[str], **options: Any) -> tuple[RoomKit, _HeldAttach]:
    kit = RoomKit(**options)
    sms = _HeldAttach("sms")
    kit.register_channel(Agent("worker", provider=MockAIProvider(responses=["Too late."])))
    kit.register_channel(sms)
    await kit.create_room(room_id="r")
    await kit.attach_channel("r", "sms")

    @kit.hook(HookTrigger.ON_TASK_DELEGATED, execution=HookExecution.ASYNC)
    async def delegated(event: RoomEvent, ctx: Any) -> None:
        heard.append("delegated")

    @kit.hook(HookTrigger.ON_TASK_COMPLETED, execution=HookExecution.ASYNC)
    async def completed(event: RoomEvent, ctx: Any) -> None:
        heard.append(f"completed:{event.metadata.get('task_status')}")

    return kit, sms


def _hold_announcement(
    kit: RoomKit, monkeypatch: pytest.MonkeyPatch
) -> tuple[asyncio.Event, asyncio.Event]:
    """The delegation's announcement waits for ``go`` once it reached it."""
    reached, go = asyncio.Event(), asyncio.Event()
    announce = kit._announce_task

    async def held(handle: DelegatedTask) -> None:
        reached.set()
        await go.wait()
        await announce(handle)

    monkeypatch.setattr(kit, "_announce_task", held)
    return reached, go


async def _let_the_close_read_its_work() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


async def test_the_close_lets_a_delegation_go_once_it_returns_though_its_caller_goes_on() -> None:
    """The close began in the delegation's attach: it waits for the task's
    end, not for what the caller does once delegate returned."""
    heard: list[str] = []
    kit, sms = await _kit(heard)
    returned, goes_on = asyncio.Event(), asyncio.Event()

    async def caller() -> DelegatedTask:
        task = await kit.delegate("r", "worker", "Go.", share_channels=["sms"])
        returned.set()
        await goes_on.wait()
        return task

    delegating = asyncio.create_task(caller())
    await sms.inside.wait()
    closing = asyncio.create_task(kit.close())
    await _let_the_close_read_its_work()
    sms.go.set()
    await returned.wait()

    await asyncio.wait_for(closing, timeout=1.0)

    goes_on.set()
    task = await delegating
    assert task.result is not None and task.result.status == "cancelled"
    assert heard == ["delegated", "completed:cancelled"]


async def test_the_close_holds_a_delegation_though_its_other_work_ends_meanwhile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The close's other work (an async hook) ends while the delegation it
    found in its attach announces its task: the close holds it still, and
    the task ends cancelled, its observers fired."""
    heard: list[str] = []
    kit, sms = await _kit(heard)
    release = asyncio.Event()

    @kit.hook(HookTrigger.AFTER_BROADCAST, execution=HookExecution.ASYNC, name="w")
    async def other_work(event: RoomEvent, ctx: Any) -> None:
        if event.room_id == "r":
            await release.wait()

    await kit.process_inbound(
        InboundMessage(channel_id="sms", sender_id="u1", content=TextContent(body="hi")),
        room_id="r",
    )
    announcing, announce = _hold_announcement(kit, monkeypatch)
    delegating = asyncio.create_task(kit.delegate("r", "worker", "Go.", share_channels=["sms"]))
    await sms.inside.wait()
    closing = asyncio.create_task(kit.close())
    sms.go.set()
    await announcing.wait()
    release.set()

    done, _ = await asyncio.wait({closing}, timeout=0.05)

    assert not done
    announce.set()
    await asyncio.wait_for(closing, timeout=1.0)
    task = await delegating
    assert task.result is not None and task.result.status == "cancelled"
    assert heard == ["delegated", "completed:cancelled"]


async def test_the_close_holds_a_delegation_no_longer_than_its_grace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The announcement of a delegation the close found in its attach
    stalls past the close's grace: the close's cut lets it go."""
    heard: list[str] = []
    kit, sms = await _kit(heard, close_grace=0.01)
    announcing, announce = _hold_announcement(kit, monkeypatch)
    delegating = asyncio.create_task(kit.delegate("r", "worker", "Go.", share_channels=["sms"]))
    await sms.inside.wait()
    closing = asyncio.create_task(kit.close())
    sms.go.set()
    await announcing.wait()

    await asyncio.wait_for(closing, timeout=1.0)

    announce.set()
    with pytest.raises(KitClosedError):  # its read, once the close released the store
        await delegating
    assert heard == []


@pytest.mark.parametrize("wait", [True, False], ids=["inline", "background"])
async def test_a_completion_callback_joining_the_close_waits_for_no_hold(wait: bool) -> None:
    """The close began in the delegation's attach: the hold ends as the
    task's end starts, so an ``on_complete`` that joins the close waits for
    nothing the close waits for, on both doors (roomkit-rs's test of that
    name). Held until delegate returned, the callback's close waited for
    the hold, which waited for the callback, until the grace ran out."""
    heard: list[str] = []
    kit, sms = await _kit(heard, close_grace=1.0)
    joined: list[bool] = []

    async def on_complete(result: Any) -> None:
        closing = asyncio.ensure_future(kit.close())
        done, _ = await asyncio.wait({closing}, timeout=0.5)
        joined.append(bool(done))
        await closing

    delegating = asyncio.create_task(
        kit.delegate(
            "r", "worker", "Go.", share_channels=["sms"], wait=wait, on_complete=on_complete
        )
    )
    await sms.inside.wait()
    closing = asyncio.create_task(kit.close())
    await _let_the_close_read_its_work()
    sms.go.set()

    await asyncio.wait_for(closing, timeout=2.0)

    task = await delegating
    assert joined == [True]
    assert task.result is not None and task.result.status == "cancelled"
    assert heard == ["delegated", "completed:cancelled"]


async def test_the_close_waits_for_the_end_of_a_delegation_it_held() -> None:
    """Once the hold of a delegation the close found in its attach is let
    go, the task's end is the kit's own work: the close waits for it within
    its grace, its observers fired before the store is released."""
    heard: list[str] = []
    kit, sms = await _kit(heard)
    ending, release = asyncio.Event(), asyncio.Event()

    async def on_complete(result: Any) -> None:
        ending.set()
        await release.wait()

    delegating = asyncio.create_task(
        kit.delegate("r", "worker", "Go.", share_channels=["sms"], on_complete=on_complete)
    )
    await sms.inside.wait()
    closing = asyncio.create_task(kit.close())
    await _let_the_close_read_its_work()
    sms.go.set()
    await ending.wait()

    done, _ = await asyncio.wait({closing}, timeout=0.05)

    assert not done
    release.set()
    await asyncio.wait_for(closing, timeout=1.0)
    task = await delegating
    assert task.result is not None and task.result.status == "cancelled"
    assert heard == ["delegated", "completed:cancelled"]


async def test_a_completion_callback_running_past_the_grace_is_cut(cut_unwind: float) -> None:
    """The close began in the delegation's attach and the task's
    ``on_complete`` runs past its grace: the close cuts that end, the
    callback cancelled with it, and the delegation still returns its task,
    ended cancelled."""
    heard: list[str] = []
    kit, sms = await _kit(heard, close_grace=0.01)
    cut: list[bool] = []

    async def on_complete(result: Any) -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cut.append(True)
            raise

    delegating = asyncio.create_task(
        kit.delegate("r", "worker", "Go.", share_channels=["sms"], on_complete=on_complete)
    )
    await sms.inside.wait()
    closing = asyncio.create_task(kit.close())
    await _let_the_close_read_its_work()
    sms.go.set()
    await asyncio.wait_for(closing, timeout=1.0)

    assert cut == [True]
    task = await asyncio.wait_for(delegating, timeout=1.0)
    assert task.result is not None and task.result.status == "cancelled"


@pytest.mark.parametrize("released", [False, True], ids=["store-kept", "store-released"])
async def test_a_close_from_the_delegation_s_own_attach_does_not_wait_for_it(
    released: bool,
) -> None:
    """A close called from inside the delegation's attach returns at once:
    it is not held by the delegation it is called from. The attach then
    resumes into the sealed kit, which refuses it with its close's error,
    though the store it released would fail it with its own (RMK-2523)."""
    heard: list[str] = []
    kit, sms = await _kit(heard, **({"store": _ReleasedStore()} if released else {}))
    closed = asyncio.Event()

    async def close_here() -> None:
        await kit.close()
        closed.set()

    sms.close_from_here = close_here
    delegating = asyncio.create_task(kit.delegate("r", "worker", "Go.", share_channels=["sms"]))
    await sms.inside.wait()
    sms.go.set()

    await asyncio.wait_for(closed.wait(), timeout=1.0)

    with pytest.raises(KitClosedError):  # the kit closed under it
        await delegating


async def test_a_delegation_whose_announcement_read_returns_once_the_store_is_sealed_is_refused(
    close_grace: float, cut_unwind: float
) -> None:
    """Past its setup calls, a delegation's announcement is reading its
    parent room's context as the close begins: the close waits for that
    read until its last unwind ran out, then seals the store, the read still
    running. Once the read returns, the delegation is refused with the
    close's error, its task never announced: no hook fires, no end is
    stored past the seal (RFC §12.10.4, RMK-2524)."""
    heard: list[str] = []
    store = _HeldContext()
    kit, sms = await _kit(heard, store=store)
    sms.go.set()
    store.held = True
    delegating = asyncio.create_task(kit.delegate("r", "worker", "Go.", share_channels=["sms"]))
    await store.inside.wait()

    await asyncio.wait_for(kit.close(), timeout=1.0)
    store.go.set()

    with pytest.raises(KitClosedError):
        await asyncio.wait_for(delegating, timeout=1.0)
    await _let_the_close_read_its_work()
    assert heard == []
