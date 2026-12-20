"""On a chat channel the conversation is the chat, not the sender (RFC §10.4).

Telegram, Teams, Discord and Buzz deliver to a chat. A user writing to the bot
privately and in a group holds two conversations, and a group's members hold
one together: a room found by its sender mixed them, and answered a private
message in the group or a group message in private.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from importlib.util import find_spec
from typing import Any

import pytest

from roomkit import HookTrigger, InboundMessage, RoomKit, TextContent
from roomkit.channels import TelegramChannel, WhatsAppPersonalChannel
from roomkit.channels.ai import AIChannel
from roomkit.models.delivery import SYSTEM_SENDER_ID
from roomkit.providers.ai.mock import MockAIProvider
from roomkit.providers.telegram import parse_telegram_webhook
from roomkit.providers.telegram.mock import MockTelegramProvider
from roomkit.providers.whatsapp.mock import MockWhatsAppProvider

ALICE, BOB = 1001, 1002
GROUP = -100500


async def _eventually(predicate: Callable[[], Any], timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


def _inbound(update: dict[str, Any]) -> InboundMessage:
    """Exercise the webhook path with the extra and routing alone in the core suite."""
    if find_spec("roomkit_providers") is not None:
        [message] = parse_telegram_webhook(update, channel_id="tg")
        return message
    item = update["message"]
    chat_id = str(item["chat"]["id"])
    identity = f"{chat_id}:{item['message_id']}"
    return InboundMessage(
        channel_id="tg",
        sender_id=str(item.get("from", {}).get("id", "")),
        content=TextContent(body=item["text"]),
        metadata={"chat_id": chat_id},
        external_id=identity,
        idempotency_key=identity,
        provider_message_id=str(item["message_id"]),
    )


class _Bot:
    """A Telegram bot whose agent joins every room the kit opens."""

    def __init__(self) -> None:
        self.telegram = MockTelegramProvider()
        self.kit = RoomKit()
        self.kit.register_channel(TelegramChannel("tg", provider=self.telegram))
        self.kit.register_channel(AIChannel("ai", provider=MockAIProvider(responses=["ok"])))
        self._update = 0

        @self.kit.hook(HookTrigger.ON_ROOM_CREATED)
        async def agent_joins(event: Any, ctx: Any) -> None:
            await self.kit.attach_channel(ctx.room.id, "ai")

    async def write(self, user: int, text: str, chat: int | None = None) -> str:
        """*user* writes in *chat* (their private chat by default); returns the room."""
        chat = user if chat is None else chat
        self._update += 1
        update = {
            "update_id": self._update,
            "message": {
                "message_id": self._update,
                "from": {"id": user, "is_bot": False, "first_name": str(user)},
                "chat": {"id": chat, "type": "private" if chat == user else "supergroup"},
                "date": 0,
                "text": text,
            },
        }
        sent = len(self.telegram.sent)
        message = _inbound(update)
        result = await self.kit.process_inbound(message)
        assert result.event is not None
        await _eventually(lambda: len(self.telegram.sent) > sent)
        return result.event.room_id

    def last_reply_chat(self) -> str:
        return self.telegram.sent[-1]["to"]


async def test_a_group_message_is_answered_in_the_group_after_a_private_chat() -> None:
    bot = _Bot()

    private = await bot.write(ALICE, "hi")
    assert bot.last_reply_chat() == str(ALICE)
    group = await bot.write(ALICE, "hi everyone", chat=GROUP)

    assert group != private
    assert bot.last_reply_chat() == str(GROUP)
    await bot.kit.close()


async def test_a_private_message_is_answered_in_private_after_a_group() -> None:
    bot = _Bot()

    group = await bot.write(BOB, "hello", chat=GROUP)
    assert bot.last_reply_chat() == str(GROUP)
    private = await bot.write(BOB, "something private")

    assert private != group
    assert bot.last_reply_chat() == str(BOB)
    await bot.kit.close()


async def test_a_groups_members_share_its_room_and_their_private_chats_stay_apart() -> None:
    bot = _Bot()

    alice_in_group = await bot.write(ALICE, "hi", chat=GROUP)
    bob_in_group = await bot.write(BOB, "hello", chat=GROUP)
    alice_private = await bot.write(ALICE, "a private question")
    bob_private = await bot.write(BOB, "another one")

    assert alice_in_group == bob_in_group
    assert len({alice_in_group, alice_private, bob_private}) == 3
    events = await bot.kit.store.list_events(alice_in_group, limit=50)
    authors = {e.source.participant_id for e in events if e.source.channel_id == "tg"}
    assert authors == {str(ALICE), str(BOB)}
    await bot.kit.close()


async def test_a_room_prepared_for_a_chat_takes_no_one_else() -> None:
    """The host prepared Alice's chat; Bob, writing first, is not answered there."""
    bot = _Bot()
    await bot.kit.create_room(room_id="alice-chat")
    await bot.kit.attach_channel("alice-chat", "ai")
    await bot.kit.attach_channel("alice-chat", "tg", metadata={"telegram_chat_id": str(ALICE)})

    bob = await bot.write(BOB, "hello")
    assert bob != "alice-chat"
    assert bot.last_reply_chat() == str(BOB)
    alice = await bot.write(ALICE, "hi")

    assert alice == "alice-chat"
    assert bot.last_reply_chat() == str(ALICE)
    await bot.kit.close()


async def test_whatsapp_personal_answers_a_private_chat_by_number_and_a_group_in_the_group() -> (
    None
):
    """WhatsApp Personal is both: a private chat is its sender's, a group the group's."""
    whatsapp = MockWhatsAppProvider()
    kit = RoomKit()
    kit.register_channel(WhatsAppPersonalChannel("wa", provider=whatsapp))
    kit.register_channel(AIChannel("ai", provider=MockAIProvider(responses=["ok"])))

    @kit.hook(HookTrigger.ON_ROOM_CREATED)
    async def agent_joins(event: Any, ctx: Any) -> None:
        await kit.attach_channel(ctx.room.id, "ai")

    async def write(sender: str, group: str = "") -> str:
        sent = len(whatsapp.sent)
        message = InboundMessage(
            channel_id="wa",
            sender_id=sender,
            content=TextContent(body="hi"),
            metadata={"group_jid": group},
        )
        result = await kit.process_inbound(message)
        assert result.event is not None
        await _eventually(lambda: len(whatsapp.sent) > sent)
        return result.event.room_id

    alice_private = await write("+15550000001")
    assert whatsapp.sent[-1]["to"] == "+15550000001"
    alice_group = await write("+15550000001", group="120363@g.us")
    assert whatsapp.sent[-1]["to"] == "120363@g.us"
    bob_group = await write("+15550000002", group="120363@g.us")
    assert whatsapp.sent[-1]["to"] == "120363@g.us"

    assert alice_group == bob_group != alice_private
    await kit.close()


async def test_a_post_with_no_author_is_its_chat_s() -> None:
    """A Telegram channel post has no ``from``: its chat is its conversation
    all the same (RFC §5.7), so the chat's posts share its room and the room
    answers there. The chat wins over an empty sender, not over the name
    ``system``, refused however it is written."""
    bot = _Bot()
    update = {
        "message": {
            "message_id": 1,
            "chat": {"id": 5, "type": "channel"},
            "date": 0,
            "text": "a post",
        },
    }

    rooms = set()
    for number in (1, 2):
        update["update_id"] = number
        message = _inbound(update)
        assert message.sender_id == ""
        result = await bot.kit.process_inbound(message)
        assert result.event is not None
        rooms.add(result.event.room_id)

    binding = await bot.kit.store.get_binding(rooms.copy().pop(), "tg")
    await bot.kit.close()
    assert len(rooms) == 1
    assert binding is not None and binding.participant_id == "5"
    assert bot.telegram.sent


@pytest.mark.parametrize(
    "carried",
    [{}, {"chat_id": True}, {"chat_id": "  "}],
    ids=["nothing", "true", "blank"],
)
async def test_a_chat_message_without_its_chat_has_no_address(carried: dict[str, Any]) -> None:
    """RFC §5.7: on a channel whose replies go to a chat only, a message that
    does not carry its chat records no one; the room opened for it names no
    recipient and, as its correspondent, the name no sender is, and does not
    take the author's private chat; its author stays the sender. A chat is read as a
    recipient is, a string that is not blank or a number: any other value
    under the chat key is no chat."""
    bot = _Bot()
    alice_private = await bot.write(ALICE, "hi")
    sent = len(bot.telegram.sent)

    result = await bot.kit.process_inbound(
        InboundMessage(
            channel_id="tg",
            sender_id=str(ALICE),
            content=TextContent(body="lost"),
            metadata=carried,
        )
    )

    assert result.event is not None
    assert result.event.source.participant_id == str(ALICE)
    room = result.event.room_id
    assert room != alice_private
    binding = await bot.kit.store.get_binding(room, "tg")
    assert binding is not None
    assert (binding.participant_id, binding.metadata) == (SYSTEM_SENDER_ID, {})
    assert len(bot.telegram.sent) == sent
    await bot.kit.close()
