"""Buzz reader and channel contracts. The native package tests relay I/O."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from roomkit.channels import BuzzChannel, WebSocketChannel
from roomkit.core.framework import RoomKit
from roomkit.models.enums import ChannelType
from roomkit.models.event import (
    EventSource,
    RoomEvent,
    SystemContent,
    TextContent,
)
from roomkit.providers.buzz import (
    BuzzConfig,
    MockBuzzProvider,
)
from roomkit.providers.utils import extract_event_text
from roomkit.sources.buzz import (
    KIND_DELETION,
    KIND_REACTION,
    KIND_STREAM_MESSAGE,
    default_message_parser,
    parse_buzz_event,
    parse_buzz_reaction,
)
from tests.conference.test_conference_realtime import until

# =============================================================================
# Helpers
# =============================================================================


def _event(**overrides: Any) -> dict[str, Any]:
    """A minimal Nostr kind-9 event dict."""
    event = {
        "id": "abc123",
        "pubkey": "sender_pubkey_hex",
        "kind": 9,
        "content": "hello world",
        "tags": [["h", "chan-uuid"]],
        "created_at": 1_700_000_000,
    }
    event.update(overrides)
    return event


def _make_event(content: Any) -> RoomEvent:
    return RoomEvent(
        room_id="r1",
        source=EventSource(channel_id="buzz-main", channel_type=ChannelType.BUZZ),
        content=content,
    )


class TestBuzzConfig:
    def test_the_relay_and_the_key_are_required(self) -> None:
        with pytest.raises(ValidationError) as refused:
            BuzzConfig()  # type: ignore[call-arg]
        assert {e["loc"][0] for e in refused.value.errors()} == {"relay_url", "private_key"}

    def test_owner_pubkey_is_normalized_and_validated(self) -> None:
        cfg = BuzzConfig(
            relay_url="wss://relay", private_key="nsec1x", owner_pubkey=" " + "A" * 64 + " "
        )
        assert cfg.owner_pubkey == "a" * 64
        for bad in ("a" * 63, "z" * 64, "npub1abc"):
            with pytest.raises(ValueError):
                BuzzConfig(relay_url="wss://relay", private_key="nsec1x", owner_pubkey=bad)

    def test_its_repr_shows_the_relay_without_its_credentials(self) -> None:
        """A relay URL may carry a user and a password, which websockets sends
        as Basic auth: the configuration's repr, which a host may log, shows
        neither."""
        cfg = BuzzConfig(relay_url="wss://user:secret@relay.example/r", private_key="nsec1x")
        assert "relay_url='wss://relay.example/r'" in repr(cfg)
        assert "secret" not in repr(cfg)
        assert "secret" not in str(cfg)
        assert cfg.relay_url == "wss://user:secret@relay.example/r"


# =============================================================================
# Inbound parsing
# =============================================================================


class TestParseBuzzEvent:
    def test_basic(self) -> None:
        msg = parse_buzz_event(_event(), "buzz-main")
        assert msg is not None
        assert msg.channel_id == "buzz-main"
        assert msg.sender_id == "sender_pubkey_hex"
        assert isinstance(msg.content, TextContent)
        assert msg.content.body == "hello world"
        assert msg.external_id == "abc123"
        assert msg.idempotency_key == "abc123"
        assert msg.metadata["buzz_channel_id"] == "chan-uuid"
        assert msg.metadata["nostr_kind"] == 9

    def test_drops_own_event(self) -> None:
        assert parse_buzz_event(_event(pubkey="me"), "buzz-main", own_pubkey="me") is None

    def test_keeps_own_when_not_ignoring(self) -> None:
        msg = parse_buzz_event(_event(pubkey="me"), "buzz-main", own_pubkey="me", ignore_own=False)
        assert msg is not None

    def test_drops_empty_content(self) -> None:
        assert parse_buzz_event(_event(content=""), "buzz-main") is None

    def test_default_parser_binds_channel_and_policy(self) -> None:
        parser = default_message_parser("buzz-x", ignore_own=True)
        assert parser(_event(pubkey="me"), "me") is None
        msg = parser(_event(), "me")
        assert msg is not None
        assert msg.channel_id == "buzz-x"

    def test_no_thread_tags_means_no_thread(self) -> None:
        msg = parse_buzz_event(_event(), "buzz-main")
        assert msg is not None
        assert msg.thread_id is None
        assert "nostr_reply_to" not in msg.metadata

    def test_direct_reply_thread_root(self) -> None:
        # A direct reply carries a single "reply"-marked e-tag: it IS the root.
        tags = [["h", "chan-uuid"], ["e", "root_id", "", "reply"]]
        msg = parse_buzz_event(_event(tags=tags), "buzz-main")
        assert msg is not None
        assert msg.thread_id == "root_id"
        assert msg.metadata["nostr_reply_to"] == "root_id"

    def test_nested_reply_resolves_to_root(self) -> None:
        tags = [
            ["h", "chan-uuid"],
            ["e", "root_id", "", "root"],
            ["e", "parent_id", "", "reply"],
        ]
        msg = parse_buzz_event(_event(tags=tags), "buzz-main")
        assert msg is not None
        assert msg.thread_id == "root_id"
        assert msg.metadata["nostr_reply_to"] == "parent_id"


class TestParseBuzzReaction:
    def test_reaction_add(self) -> None:
        ev = _event(kind=KIND_REACTION, content="🔥", tags=[["e", "target_id"]])
        data = parse_buzz_reaction(ev)
        assert data == {
            "action": "add",
            "emoji": "🔥",
            "user_id": "sender_pubkey_hex",
            "target_event_id": "target_id",
            "reaction_event_id": "abc123",
        }

    def test_a_reaction_s_target_is_its_last_e_tag(self) -> None:
        """NIP-25, as Block's relay reads it: the last e tag is the target."""
        ev = _event(kind=KIND_REACTION, content="🔥", tags=[["e", "root_id"], ["e", "target_id"]])
        assert parse_buzz_reaction(ev)["target_event_id"] == "target_id"

    def test_a_deletion_s_target_is_its_first_e_tag(self) -> None:
        ev = _event(kind=KIND_DELETION, content="", tags=[["e", "r1"], ["e", ""]])
        assert parse_buzz_reaction(ev)["reaction_event_id"] == "r1"

    def test_deletion_becomes_remove(self) -> None:
        ev = _event(kind=KIND_DELETION, content="", tags=[["e", "reaction_id"]])
        data = parse_buzz_reaction(ev)
        assert data == {
            "action": "remove",
            "user_id": "sender_pubkey_hex",
            "reaction_event_id": "reaction_id",
        }

    def test_other_kinds_and_missing_target_are_none(self) -> None:
        assert parse_buzz_reaction(_event(kind=KIND_STREAM_MESSAGE)) is None
        assert parse_buzz_reaction(_event(kind=KIND_REACTION, tags=[["h", "c"]])) is None
        # A threaded chat message carries e-tags too — it is not a reaction.
        threaded = _event(kind=KIND_STREAM_MESSAGE, tags=[["e", "root_id", "", "reply"]])
        assert parse_buzz_reaction(threaded) is None


# =============================================================================
# Mock provider
# =============================================================================


class TestMockBuzzProvider:
    async def test_records_sends(self) -> None:
        provider = MockBuzzProvider()
        result = await provider.send(_make_event(TextContent(body="hi")), to="chan-uuid")
        assert result.success
        assert provider.sent == [{"event": provider.sent[0]["event"], "to": "chan-uuid"}]

    async def test_records_reactions(self) -> None:
        provider = MockBuzzProvider()
        assert (await provider.send_reaction("evt1", "👍")).success
        assert (await provider.remove_reaction("react1")).success
        assert provider.reactions == [
            {"action": "add", "target": "evt1", "emoji": "👍"},
            {"action": "remove", "target": "react1"},
        ]


class TestBuzzInboundIntegration:
    async def test_parsed_message_flows_through_pipeline(self) -> None:
        kit = RoomKit()
        kit.register_channel(BuzzChannel("buzz-main", provider=MockBuzzProvider()))
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "buzz-main")

        inbound = parse_buzz_event(_event(content="ping"), "buzz-main")
        assert inbound is not None
        result = await kit.process_inbound(inbound)

        assert not result.blocked
        assert result.event is not None
        assert result.event.content.body == "ping"
        assert result.event.source.channel_type == ChannelType.BUZZ


class TestBuzzOutboundDelivery:
    @pytest.mark.parametrize(
        "blank",
        [TextContent(body=""), SystemContent(body="", code="notice", data={"n": 1})],
        ids=["text", "system"],
    )
    async def test_a_long_body_reaches_the_provider_within_the_relay_s_limit(
        self, blank: TextContent | SystemContent
    ) -> None:
        """The relay takes 65,536 bytes of UTF-8: a text or a system notice
        the kit cuts to the channel's max_length (code points, RFC §5.8,
        §6.6) fits it, whatever its characters, the notice's other fields
        kept. Each emoji here is four bytes."""
        provider = MockBuzzProvider()
        kit = RoomKit()
        kit.register_channel(BuzzChannel("buzz-main", provider=provider))
        kit.register_channel(WebSocketChannel("bank"))
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "bank")
        await kit.attach_channel(
            "r1", "buzz-main", metadata={"buzz_channel_id": "11111111-1111-4111-8111-111111111111"}
        )

        content = blank.model_copy(update={"body": "\N{GRINNING FACE}" * 70_000})
        await kit.send_event("r1", "bank", content)
        await until(lambda: bool(provider.sent))

        sent = provider.sent[0]["event"].content
        assert sent.model_copy(update={"body": ""}) == blank
        assert len(sent.body) == 16_384 and sent.body.endswith("...")
        assert len(extract_event_text(provider.sent[0]["event"]).encode()) <= 65_536
        await kit.close()


class TestBuzzConfigFromEnv:
    def test_reads_the_reserved_triplet(self, monkeypatch) -> None:
        monkeypatch.setenv("BUZZ_PRIVATE_KEY", "nsec1fromenv")
        monkeypatch.setenv("BUZZ_RELAY_URL", "wss://relay.env")
        monkeypatch.setenv("BUZZ_AUTH_TAG", '["auth","o","",""]')
        cfg = BuzzConfig.from_env(owner_pubkey="b" * 64)
        assert cfg.private_key.get_secret_value() == "nsec1fromenv"
        assert cfg.relay_url == "wss://relay.env"
        assert cfg.auth_tag == '["auth","o","",""]'
        assert cfg.owner_pubkey == "b" * 64

    def test_nostr_private_key_alias(self, monkeypatch) -> None:
        monkeypatch.delenv("BUZZ_PRIVATE_KEY", raising=False)
        monkeypatch.setenv("NOSTR_PRIVATE_KEY", "nsec1alias")
        monkeypatch.setenv("BUZZ_RELAY_URL", "wss://relay.env")
        monkeypatch.delenv("BUZZ_AUTH_TAG", raising=False)
        cfg = BuzzConfig.from_env()
        assert cfg.private_key.get_secret_value() == "nsec1alias"
        assert cfg.auth_tag is None

    def test_identity_is_fail_closed(self, monkeypatch) -> None:
        monkeypatch.setenv("BUZZ_PRIVATE_KEY", "")
        monkeypatch.delenv("NOSTR_PRIVATE_KEY", raising=False)
        monkeypatch.setenv("BUZZ_RELAY_URL", "wss://relay.env")
        with pytest.raises(ValueError, match="identityless"):
            BuzzConfig.from_env()
        monkeypatch.setenv("BUZZ_PRIVATE_KEY", "nsec1x")
        monkeypatch.delenv("BUZZ_RELAY_URL")
        with pytest.raises(ValueError, match="BUZZ_RELAY_URL"):
            BuzzConfig.from_env()


class TestHuddleAnnouncementParser:
    def _announcement(self, **overrides) -> dict:
        event = {
            "id": "evt48100",
            "kind": 48100,
            "pubkey": "creator_pubkey",
            "created_at": 1_000,
            "content": '{"ephemeral_channel_id": "huddle-uuid"}',
            "tags": [["h", "parent-uuid"]],
        }
        event.update(overrides)
        return event

    def test_emits_message_with_huddle_id(self) -> None:
        from roomkit.sources.buzz import huddle_announcement_parser

        parser = huddle_announcement_parser("buzz-events")
        msg = parser(self._announcement(), None)
        assert msg is not None
        assert msg.channel_id == "buzz-events"
        assert msg.metadata["ephemeral_channel_id"] == "huddle-uuid"
        assert msg.idempotency_key == "evt48100"

    def test_drops_other_kinds_and_malformed_content(self) -> None:
        from roomkit.sources.buzz import huddle_announcement_parser

        parser = huddle_announcement_parser("buzz-events")
        assert parser(self._announcement(kind=9), None) is None
        assert parser(self._announcement(content="not json"), None) is None
        assert parser(self._announcement(content="{}"), None) is None

    def test_started_after_drops_replayed_history(self) -> None:
        from roomkit.sources.buzz import huddle_announcement_parser

        parser = huddle_announcement_parser("buzz-events", started_after=2_000)
        assert parser(self._announcement(created_at=1_999), None) is None
        assert parser(self._announcement(created_at=2_000), None) is not None
