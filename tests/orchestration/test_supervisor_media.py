"""Explicit image routing in one-pass teams (RFC §19.7.3)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from roomkit import Agent, EventType, InboundMessage, RoomKit, Supervisor, TextContent
from roomkit.models import CompositeContent, MediaContent
from roomkit.providers.ai import AIContext, AIImagePart, AIResponse, MockAIProvider
from tests.test_framework import SimpleChannel

PNG = "data:image/png;base64,AQIDBA=="
PHOTO = MediaContent(url=PNG, mime_type="image/png")


def images(model: MockAIProvider) -> list[str]:
    return [
        part.url
        for message in model.calls[0].messages
        if isinstance(message.content, list)
        for part in message.content
        if isinstance(part, AIImagePart)
    ]


@pytest.mark.parametrize("words", ["", "What is visible?"])
@pytest.mark.parametrize("route", [False, True])
async def test_only_the_named_worker_sees_pixels(words: str, route: bool) -> None:
    barrier = asyncio.Barrier(2)

    class Together(MockAIProvider):
        async def generate(self, context: AIContext) -> AIResponse:
            if words:
                await asyncio.wait_for(barrier.wait(), timeout=3)
            return await super().generate(context)

    lead = MockAIProvider(responses=["combined"], vision=True)
    vision = Together(responses=["seen-by-vision"], vision=True)
    other = Together(responses=["intent-only"], vision=True)
    kit = RoomKit(
        orchestration=Supervisor(
            Agent("lead", provider=lead),
            [Agent("vision", provider=vision), Agent("intent", provider=other)],
            auto_delegate=True,
            strategy="parallel",
            refine_task=False,
            media_workers=["vision"] if route else [],
        )
    )
    try:
        chat = SimpleChannel("chat")
        kit.register_channel(chat)
        await kit.create_room(room_id="r")
        await kit.attach_channel("r", "chat")
        content = CompositeContent(parts=[TextContent(body=words), PHOTO]) if words else PHOTO
        result = await kit.process_inbound(
            InboundMessage(channel_id="chat", sender_id="u", content=content)
        )
        assert result.error is None
        assert len(lead.calls) == 1
        assert images(lead) == [PNG]
        assert len(vision.calls) == int(route)
        assert len(other.calls) == int(route and bool(words))
        assert [e.content for e in chat.delivered] == [TextContent(body="combined")]
        events = await kit.store.list_events("r")
        assert [e.content for e in events if e.type == EventType.MESSAGE] == [
            content,
            TextContent(body="combined"),
        ]
        if route:
            assert images(vision) == [PNG]
            assert "seen-by-vision" in str(lead.calls[0].messages)
            if words:
                assert images(other) == []
                assert PNG not in str(other.calls)
                assert words in str(other.calls[0].messages)
                assert "intent-only" in str(lead.calls[0].messages)
    finally:
        await kit.close()


async def test_private_images_resolve_in_parent_and_stay_out_of_the_task_log() -> None:
    resolved = []

    async def resolve(media: MediaContent, room_id: str) -> bytes:
        resolved.append((media.url, room_id))
        return bytes([1, 2, 3, 4])

    kit = RoomKit(media_resolver=resolve)
    try:
        model = MockAIProvider(responses=["done"], vision=True)
        kit.register_channel(Agent("worker", provider=model))
        await kit.create_room(room_id="p")
        task = await kit.delegate(
            "p",
            "worker",
            "Describe",
            wait=True,
            images=[MediaContent(url="photo://local/id", mime_type="image/png")],
        )
        assert resolved == [("photo://local/id", "p")]
        assert images(model) == [PNG]
        events = await kit.store.list_events(task.child_room_id)
        assert [e.content for e in events if e.type == EventType.MESSAGE] == [
            TextContent(body="Describe"),
            TextContent(body="done"),
        ]
        assert PNG not in str(events)
        assert PNG not in str((await kit.get_room(task.child_room_id)).metadata)
    finally:
        await kit.close()


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"wait": True, "share_channels": ["chat"]},
        {"wait": True, "require_structured_result": True},
    ],
)
async def test_refuse_unsupported_image_delivery_before_start(options: dict[str, Any]) -> None:
    kit = RoomKit()
    try:
        with pytest.raises(ValueError, match="private inline"):
            await kit.delegate("r", "worker", "test", images=[PHOTO], **options)
    finally:
        await kit.close()


@pytest.mark.parametrize(
    "options",
    [
        {"media_workers": ["missing"]},
        {"refine_task": True},
        {"strategy": "sequential"},
        {"share_channels": ["chat"]},
        {"async_delivery": True},
    ],
)
def test_invalid_team(options: dict[str, Any]) -> None:
    settings: dict[str, Any] = dict(
        strategy="parallel", auto_delegate=True, refine_task=False, media_workers=["vision"]
    )
    with pytest.raises(ValueError, match="media_workers"):
        Supervisor("boss", ["vision"], **(settings | options))


async def test_application_attachment_stays_out_of_the_text_record() -> None:
    lead = MockAIProvider(responses=["answer"], vision=True)
    vision = MockAIProvider(responses=["selected a PDF"], vision=True)
    kit = RoomKit(
        attached_media=lambda e: [PHOTO] if e.source.channel_id == "desktop" else [],
        orchestration=Supervisor(
            Agent("lead", provider=lead),
            [Agent("vision", provider=vision)],
            auto_delegate=True,
            strategy="parallel",
            refine_task=False,
            media_workers=["vision"],
        ),
    )
    try:
        kit.register_channel(SimpleChannel("desktop"))
        await kit.create_room(room_id="r")
        await kit.attach_channel("r", "desktop")
        content = TextContent(body="What did I select?")
        await kit.process_inbound(
            InboundMessage(channel_id="desktop", sender_id="u", content=content)
        )
        assert images(vision) == images(lead) == [PNG]
        assert "selected a PDF" in str(lead.calls[0].messages)
        timeline = await kit.store.list_events("r")
        assert [e.content for e in timeline if e.type == EventType.MESSAGE] == [
            content,
            TextContent(body="answer"),
        ]
        assert PNG not in str(timeline)
    finally:
        await kit.close()
