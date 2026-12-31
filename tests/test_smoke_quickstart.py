"""Exercise the quickstart with the base package and a local mock AI."""

from __future__ import annotations

from roomkit import (
    AIChannel,
    ChannelCategory,
    EventType,
    HookResult,
    HookTrigger,
    InboundMessage,
    RoomContext,
    RoomEvent,
    RoomKit,
    TextContent,
    WebSocketChannel,
)
from roomkit.providers.ai import MockAIProvider


class TestReadmeQuickstart:
    async def test_quickstart_flow(self) -> None:
        kit = RoomKit()

        # Register channels
        ws = WebSocketChannel("ws-user")
        ai = AIChannel("ai-bot", provider=MockAIProvider(responses=["Hello!"]))
        kit.register_channel(ws)
        kit.register_channel(ai)

        # Create a room and attach channels
        await kit.create_room(room_id="room-1")
        await kit.attach_channel("room-1", "ws-user")
        await kit.attach_channel("room-1", "ai-bot", category=ChannelCategory.INTELLIGENCE)

        # Add a broadcast hook
        @kit.hook(HookTrigger.BEFORE_BROADCAST, name="filter")
        async def block_spam(event: RoomEvent, ctx: RoomContext) -> HookResult:
            if isinstance(event.content, TextContent) and "spam" in event.content.body:
                return HookResult.block("spam detected")
            return HookResult.allow()

        # Process a message — it gets stored, broadcast, and the AI responds
        result = await kit.process_inbound(
            InboundMessage(
                channel_id="ws-user", sender_id="user-1", content=TextContent(body="Hi")
            )
        )
        assert not result.blocked

        # Channel attachments also add events before either message arrives.
        events = await kit.store.list_events("room-1")
        messages = [
            (event.source.channel_id, event.content.body)
            for event in events
            if event.type == EventType.MESSAGE and isinstance(event.content, TextContent)
        ]
        assert messages == [("ws-user", "Hi"), ("ai-bot", "Hello!")]
        await kit.close_room("room-1")
        await kit.close()

    async def test_spam_blocked(self) -> None:
        """The same hook can block an incoming message without an AI channel."""
        kit = RoomKit()

        ws = WebSocketChannel("ws-user")
        kit.register_channel(ws)

        await kit.create_room(room_id="room-1")
        await kit.attach_channel("room-1", "ws-user")

        @kit.hook(HookTrigger.BEFORE_BROADCAST, name="filter")
        async def block_spam(event: RoomEvent, ctx: RoomContext) -> HookResult:
            if isinstance(event.content, TextContent) and "spam" in event.content.body:
                return HookResult.block("spam detected")
            return HookResult.allow()

        result = await kit.process_inbound(
            InboundMessage(
                channel_id="ws-user",
                sender_id="user-1",
                content=TextContent(body="buy cheap spam now"),
            )
        )
        assert result.blocked
        await kit.close()
