"""Edit and delete a platform's message by the id the platform gave it.

A platform such as Telegram, Teams or WhatsApp changes a message by its own
id, not by RoomKit's event id (RFC §5.13, §6.6). A provider that says so,
``changes_by_provider_message_id``, makes its channel declare edits and
deletes; the channel's deliveries then keep the platform's ids on the event,
and a change reaches the provider's ``send()`` with them in
``target_provider_message_ids``. Shows:
- the ids a delivery kept, a success included
- an edit of a text sent as one message, handed natively with its id
- a message sent as several: its edit reaches the chat as its text form, a
  new message, and its delete names every id
- a WebSocket client, which changes by the event's id, handed every change

The provider below prints the Bot API calls it would make, so the example
runs offline; ``TelegramBotProvider`` makes them.

Run with:
    uv run python examples/edit_delete_by_platform_id.py
"""

from __future__ import annotations

import asyncio

from roomkit import (
    EventType,
    ProviderResult,
    RoomEvent,
    RoomKit,
    TelegramChannel,
    TextContent,
    WebSocketChannel,
)
from roomkit.models import DeleteContent, EditContent
from roomkit.providers.telegram import TelegramProvider

ROOM = "support"


class PrintingTelegram(TelegramProvider):
    """A Telegram stand-in: prints the Bot API call each send would make,
    numbering the messages it sends from 100. A text longer than 20
    characters goes out as two messages, as a long text does on Telegram."""

    def __init__(self) -> None:
        self._next = 100

    @property
    def changes_by_provider_message_id(self) -> bool:
        return True

    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        content = event.content
        if isinstance(content, EditContent):
            ids = content.target_provider_message_ids or []
            new = content.new_content
            text = new.body if isinstance(new, TextContent) else ""
            print(f"   telegram: editMessageText(chat={to}, message_id={ids[0]}, {text!r})")
            return ProviderResult(success=True, provider_message_id=ids[0])
        if isinstance(content, DeleteContent):
            ids = content.target_provider_message_ids or []
            print(f"   telegram: deleteMessages(chat={to}, message_ids={ids})")
            return ProviderResult(success=True, provider_message_id=ids[0])
        body = content.body if isinstance(content, TextContent) else ""
        parts = [body[:20], body[20:]] if len(body) > 20 else [body]
        ids = []
        for part in parts:
            ids.append(str(self._next))
            print(f"   telegram: sendMessage(chat={to}, {part!r}) -> {self._next}")
            self._next += 1
        return ProviderResult(
            success=True, provider_message_id=ids[0], metadata={"sent_message_ids": ids}
        )


async def say(kit: RoomKit, content: TextContent | EditContent | DeleteContent) -> RoomEvent:
    event_type = EventType.MESSAGE
    if isinstance(content, EditContent):
        event_type = EventType.EDIT
    elif isinstance(content, DeleteContent):
        event_type = EventType.DELETE
    return await kit.send_event(
        ROOM, "agent-desk", content, event_type=event_type, participant_id="agent-1"
    )


async def main() -> None:
    kit = RoomKit()
    desk = WebSocketChannel("agent-desk")
    client = WebSocketChannel("web-client")
    telegram = TelegramChannel("telegram", provider=PrintingTelegram())
    for channel in (desk, client, telegram):
        kit.register_channel(channel)

    async def web_client(_connection: str, event: RoomEvent) -> None:
        # A WebSocket client changes a message by the event's id: it is
        # handed every change natively, with no platform id.
        print(f"   web client: {event.type.value} {type(event.content).__name__}")

    client.register_connection("c1", web_client, room_id=ROOM)
    await kit.create_room(room_id=ROOM)
    for channel_id in ("agent-desk", "web-client"):
        await kit.attach_channel(ROOM, channel_id)
    await kit.attach_channel(ROOM, "telegram", metadata={telegram.recipient_key: "4242"})
    caps = telegram.capabilities()
    print(
        "Telegram declares edits and deletes by the platform's id:",
        caps.supports_edit,
        caps.supports_delete,
        caps.changes_by_provider_message_id,
    )

    print("\n1. A short message")
    hello = await say(kit, TextContent(body="Hello!"))
    stored = await kit.store.get_event(hello.id)
    assert stored is not None
    print("   kept:", stored.delivery_results["telegram"]["provider_message_id"])

    print("\n2. Its edit: native, with Telegram's id")
    await say(kit, EditContent(target_event_id=hello.id, new_content=TextContent(body="Hi!")))

    print("\n3. A message Telegram gets as two")
    long = await say(kit, TextContent(body="Your order 1234 has shipped today."))

    print("\n4. Its edit: two messages cannot be rewritten as one, so a new message")
    fix = TextContent(body="Your order 1234 ships tomorrow.")
    await say(kit, EditContent(target_event_id=long.id, new_content=fix))

    print("\n5. Its delete: every message it was sent as")
    await say(kit, DeleteContent(target_event_id=long.id))

    await kit.close()


if __name__ == "__main__":
    asyncio.run(main())
