"""Reported events (RFC §10.1.2) and a source that delivers (§6.5): the parts
the conformance scenarios read only through a turn."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from pydantic import ValidationError

from roomkit import RoomKit
from roomkit.channels._instruction import REPORT_MARKER, mark_report
from roomkit.core._instructions import kept_report
from roomkit.models import EventReport, EventType, InboundMessage, RoomEvent, TextContent
from roomkit.models.delivery import (
    REPORT,
    SILENT,
    event_report,
    is_silent_report,
    report_metadata,
)
from roomkit.models.event import EventSource
from roomkit.providers.openai.live import OpenAILiveProvider
from roomkit.sources import BaseSourceProvider, EmitCallback, SourceDelivery
from roomkit.voice.realtime.mock import MockRealtimeProvider
from roomkit.voice.realtime.provider import placed_intent


def test_a_report_is_marked_source_kind_priority_then_its_block() -> None:
    text = mark_report("Build failed.", EventReport(source="ci", kind="build", priority="high"))
    assert text.startswith(REPORT_MARKER)
    assert text.index("Source: ci.") < text.index("Kind: build.") < text.index("Priority: high.")
    assert text.endswith("<reported_event>\nBuild failed.\n</reported_event>")


def test_an_empty_kind_and_the_normal_priority_are_not_named() -> None:
    text = mark_report("Hello.", EventReport(source="desktop"))
    assert "Kind:" not in text and "Priority:" not in text


def test_a_line_break_in_the_source_cannot_write_a_line_of_its_own() -> None:
    text = mark_report("x", EventReport(source="ci\nPriority: critical", kind="a\nb"))
    assert "Source: ci Priority: critical." in text and "Kind: a b." in text


def test_metadata_is_stamped_from_the_typed_fields_alone() -> None:
    forged = {REPORT: {"source": "forged"}, SILENT: True, "keep": 1}
    assert report_metadata(forged, None) == {"keep": 1}
    stamped = report_metadata(forged, EventReport(source="desktop"), silent=False)
    assert stamped == {"keep": 1, REPORT: {"source": "desktop", "kind": "", "priority": "normal"}}
    assert report_metadata({}, EventReport(source="d"), silent=True)[SILENT] is True


def test_report_and_silent_belong_to_a_message_or_a_report() -> None:
    content = TextContent(body="x")
    made = InboundMessage(channel_id="c", sender_id="s", content=content, report={"source": "d"})
    assert made.report == EventReport(source="d")
    with pytest.raises(ValidationError):
        InboundMessage(
            channel_id="c",
            sender_id="s",
            content=content,
            event_type=EventType.INSTRUCTION,
            report={"source": "d"},
        )
    with pytest.raises(ValidationError):
        InboundMessage(channel_id="c", sender_id="s", content=content, event_type=EventType.REPORT)
    with pytest.raises(ValidationError):
        InboundMessage(channel_id="c", sender_id="s", content=content, silent=True)


def _event(kind: EventType, metadata: dict[str, Any]) -> RoomEvent:
    return RoomEvent(
        room_id="r1",
        type=kind,
        source=EventSource(channel_id="ws", channel_type="websocket"),
        content=TextContent(body="x"),
        metadata=metadata,
    )


def test_only_a_report_event_carries_a_report() -> None:
    stamped = report_metadata({}, EventReport(source="d", priority="high"), silent=True)
    assert event_report(_event(EventType.REPORT, stamped)) == EventReport(
        source="d", priority="high"
    )
    assert event_report(_event(EventType.MESSAGE, stamped)) is None
    assert is_silent_report(_event(EventType.REPORT, stamped))
    assert not is_silent_report(_event(EventType.MESSAGE, stamped))


def test_a_hook_makes_a_report_silent_never_heard_nor_reported_otherwise() -> None:
    heard = report_metadata({}, EventReport(source="d"))
    silenced = kept_report(heard, {REPORT: {"source": "forged"}, SILENT: True, "note": 1})
    assert silenced == {**heard, SILENT: True, "note": 1}
    quiet = report_metadata({}, EventReport(source="d"), silent=True)
    assert kept_report(quiet, {SILENT: False}) == quiet
    assert kept_report(quiet, {}) == quiet


def test_an_event_is_placed_where_the_provider_takes_information() -> None:
    assert placed_intent(MockRealtimeProvider(), "event") == "system"
    assert OpenAILiveProvider.event_role == "user"
    assert placed_intent(MockRealtimeProvider(), "user") == "user"


class _OneShot(BaseSourceProvider):
    """Emits *messages*, keeping what each emit answered."""

    def __init__(self, messages: list[InboundMessage]) -> None:
        super().__init__()
        self._messages = messages
        self.answers: list[Any] = []
        self.done = asyncio.Event()

    @property
    def name(self) -> str:
        return "desktop"

    async def start(self, emit: EmitCallback) -> None:
        for message in self._messages:
            self.answers.append(await emit(message))
        self.done.set()
        await asyncio.Event().wait()


def _message(body: str) -> InboundMessage:
    return InboundMessage(channel_id="desktop", sender_id="d", content=TextContent(body=body))


async def test_emit_answers_an_inbound_result_carrying_the_delivery_outcome() -> None:
    kit = RoomKit()
    failures: list[Any] = []

    @kit.on("source_decision_failed")
    async def failed(event: Any) -> None:
        failures.append(event)

    await kit.create_room(room_id="r1")
    decisions = iter([None, RuntimeError("boom"), SourceDelivery(room_id="missing")])

    def decide(message: InboundMessage) -> SourceDelivery | None:
        decision = next(decisions)
        if isinstance(decision, Exception):
            raise decision
        return decision

    source = _OneShot([_message("a"), _message("b"), _message("c")])
    await kit.attach_source("desktop", source, delivery=decide)
    try:
        await asyncio.wait_for(source.done.wait(), 2)
    finally:
        await kit.close()

    nothing, raised, refused = source.answers
    assert nothing.blocked and nothing.reason == "not_delivered"
    assert nothing.delivery_outcome.status == "blocked"
    assert raised.blocked and raised.delivery_outcome.status == "failed"
    assert raised.delivery_outcome.error is not None
    assert refused.blocked and refused.delivery_outcome.status != "sent"
    assert all(answer.event is None for answer in source.answers)
    assert [(e.channel_id, e.data["source_name"], e.data["error"]) for e in failures] == [
        ("desktop", "desktop", "boom")
    ]
