"""An emit callback belongs to a single attachment, even across an asynchronous decision."""

import asyncio

import pytest

from roomkit import RoomKit
from roomkit.models import InboundMessage, TextContent
from roomkit.sources import SourceDelivery
from tests.test_sources import MockSource


@pytest.mark.parametrize("routed", [False, True])
async def test_detached_emit_never_waits_for_an_unavailable_permit(routed: bool) -> None:
    source = MockSource("desktop")
    msg = InboundMessage(
        channel_id="desktop", sender_id="desktop", content=TextContent(body="edit")
    )
    async with RoomKit() as kit:
        await kit.attach_source(
            "desktop",
            source,
            max_concurrent_emits=0,
            delivery=SourceDelivery("room", silent=True) if routed else None,
        )
        await asyncio.sleep(0)
        waiting = [asyncio.create_task(source.emit_message(msg)) for _ in range(2)]
        await asyncio.sleep(0)
        assert all(not task.done() for task in waiting)
        await kit.detach_source("desktop")
        queued = await asyncio.wait_for(asyncio.gather(*waiting), 1)
        assert all(r.blocked and r.reason == "source_detached" for r in queued)
        result = await asyncio.wait_for(source.emit_message(msg), 1)
        assert result.blocked
        assert result.reason == "source_detached"
        if routed:
            assert result.delivery_outcome is not None
            assert result.delivery_outcome.reason == "source_detached"
        else:
            assert result.delivery_outcome is None


async def test_decision_finishing_after_reattachment_cannot_publish() -> None:
    entered, release = asyncio.Event(), asyncio.Event()
    source = MockSource("desktop")
    msg = InboundMessage(
        channel_id="desktop", sender_id="desktop", content=TextContent(body="edit")
    )

    async def decide(_: InboundMessage) -> SourceDelivery:
        entered.set()
        await release.wait()
        return SourceDelivery("room", silent=True)

    async with RoomKit() as kit:
        await kit.attach_source("desktop", source, delivery=decide)
        await asyncio.sleep(0)
        sending = asyncio.create_task(source.emit_message(msg))
        await asyncio.wait_for(entered.wait(), 1)
        await kit.detach_source("desktop")
        await kit.attach_source("desktop", source, delivery=decide)
        release.set()
        result = await asyncio.wait_for(sending, 1)
        assert result.blocked and result.reason == "source_detached"
        assert result.delivery_outcome is not None and result.delivery_outcome.event_id is None
