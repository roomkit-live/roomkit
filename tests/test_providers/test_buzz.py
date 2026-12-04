"""Tests for the Buzz (Nostr relay) provider and source parser.

These tests carry no ``buzzkit`` dependency: the parser is pure and the provider
tests drive a fake source, so the whole delivery + inbound path is covered
without a live relay.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import urlsplit

import httpx
import pytest
from pydantic import ValidationError
from websockets.exceptions import InvalidProxy, InvalidURI, SecurityError

import roomkit.sources.buzz as buzz_module
from roomkit.channels import BuzzChannel, WebSocketChannel
from roomkit.core.framework import RoomKit
from roomkit.models.enums import ChannelType
from roomkit.models.event import (
    ChannelData,
    EventSource,
    RoomEvent,
    SystemContent,
    TextContent,
)
from roomkit.providers.buzz import (
    BuzzAgent,
    BuzzAgentStopCause,
    BuzzConfig,
    BuzzProvider,
    MockBuzzProvider,
)
from roomkit.providers.utils import extract_event_text
from roomkit.sources.base import SourceStatus
from roomkit.sources.buzz import (
    KIND_DELETION,
    KIND_REACTION,
    KIND_STREAM_MESSAGE,
    BuzzRelaySource,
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


def _make_source(*, result: dict[str, Any] | None = None, client: bool = True) -> MagicMock:
    """Fake BuzzRelaySource exposing a client with an async send_message."""
    source = MagicMock()
    if client:
        c = MagicMock()
        ok = (
            result if result is not None else {"accepted": True, "event_id": "evt1", "message": ""}
        )
        c.send_message = AsyncMock(return_value=ok)
        c.react = AsyncMock(return_value=ok)
        c.remove_reaction = AsyncMock(return_value=ok)
        source.client = c
    else:
        source.client = None
    return source


def _make_event(content: Any) -> RoomEvent:
    return RoomEvent(
        room_id="r1",
        source=EventSource(channel_id="buzz-main", channel_type=ChannelType.BUZZ),
        content=content,
    )


def _urllib_refusal(url: str) -> ValueError:
    """urllib's own refusal of *url*, as websockets meets it."""
    try:
        urlsplit(url)
    except ValueError as refusal:
        return refusal
    raise AssertionError(f"urllib took {url!r}")


# =============================================================================
# Config
# =============================================================================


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


# =============================================================================
# Outbound provider (via shared client)
# =============================================================================


ROOT = "ab" * 32  # a Nostr event id: 64 hex digits

# Each provider call, by the client method it goes through.
_CALLS: dict[str, tuple[str, Callable[[BuzzProvider], Any]]] = {
    "send": (
        "send_message",
        lambda p: p.send(_make_event(TextContent(body="hi")), to="chan-uuid"),
    ),
    "send_reaction": ("react", lambda p: p.send_reaction("evt", "👍")),
    "remove_reaction": ("remove_reaction", lambda p: p.remove_reaction("reaction_evt")),
}


class TestBuzzProvider:
    async def test_send_text(self) -> None:
        source = _make_source()
        provider = BuzzProvider(source)
        result = await provider.send(_make_event(TextContent(body="hi there")), to="chan-uuid")
        assert result.success
        assert result.provider_message_id == "evt1"
        source.client.send_message.assert_awaited_once_with("chan-uuid", "hi there")

    async def test_empty_message(self) -> None:
        provider = BuzzProvider(_make_source())
        result = await provider.send(_make_event(TextContent(body="")), to="chan-uuid")
        assert not result.success
        assert result.error == "empty_message"
        assert result.metadata == {"retryable": False}

    async def test_not_ready_guard(self) -> None:
        provider = BuzzProvider(_make_source(client=False))
        result = await provider.send(_make_event(TextContent(body="hi")), to="chan-uuid")
        assert not result.success
        assert result.error == "buzz_not_ready"

    @pytest.mark.parametrize("call", list(_CALLS))
    @pytest.mark.parametrize(
        ("answer", "error"),
        [
            (
                {"accepted": False, "event_id": "x", "message": "duplicate: already have this"},
                "duplicate: already have this",
            ),
            ({"accepted": False, "event_id": "x", "message": ""}, "not_accepted"),
            ({"event_id": "x", "message": ""}, "not_accepted"),
            (["x"], "not_accepted"),
        ],
    )
    async def test_an_event_the_relay_does_not_accept_fails_with_its_reason(
        self, call, answer, error
    ) -> None:
        provider = BuzzProvider(_make_source(result=answer))
        result = await _CALLS[call][1](provider)
        event_id = answer.get("event_id") if isinstance(answer, dict) else None
        assert (result.success, result.provider_message_id, result.error) == (
            False,
            event_id,
            error,
        )

    @pytest.mark.parametrize("call", list(_CALLS))
    @pytest.mark.parametrize(
        ("failure", "error"),
        [
            (
                RuntimeError("HTTP bridge error 500 on /events: boom"),
                "HTTP bridge error 500 on /events: boom",
            ),
            # httpx's ReadError and ReadTimeout carry no words either.
            (ConnectionResetError(), "ConnectionResetError"),
            (TimeoutError(), "TimeoutError"),
        ],
    )
    async def test_a_failure_becomes_a_failed_result_with_its_words(
        self, call, failure, error
    ) -> None:
        source = _make_source()
        setattr(source.client, _CALLS[call][0], AsyncMock(side_effect=failure))
        result = await _CALLS[call][1](BuzzProvider(source))
        assert (result.success, result.error) == (False, error)

    @pytest.mark.parametrize("call", list(_CALLS))
    @pytest.mark.parametrize(
        ("refused", "words", "piece"),
        [
            # An unencoded "/" ends the authority: httpx reads the password's
            # head as the port.
            ("http://user:s3cr/et@proxy.example:3128", "Invalid port: '***'", "s3cr"),
            ("http://proxy.example:s3'cr", "Invalid port: '***'", "s3"),
            ("http://user:pw@1.2.3.999:3128", "Invalid IPv4 address: '***'", "999"),
            ("http://user:pw@[s3cr::zz]:3128", "Invalid IPv6 address: '***'", "s3cr"),
            (
                "http://user:pw@s3crét‍́.example:3128",
                "Invalid IDNA hostname: '***'",
                "s3cr",
            ),
            (
                "http://user:s3cr\tet@proxy.example:3128",
                "Invalid non-printable ASCII character in URL, '***' at position 16.",
                "\\t",
            ),
            (
                "ftp://user:s3cr@proxy.example:3128",
                "Unknown scheme for proxy URL URL('ftp://proxy.example:3128')",
                "user",
            ),
            # httpx cuts the authority before the "@": its repr has no user
            # information to mask, and the password stays in its path.
            *(
                (
                    f"ftp://user:12{cut}cr3t@proxy.example:3128",
                    "Unknown scheme for proxy URL URL('ftp://proxy.example:3128')",
                    "cr3t",
                )
                for cut in "/#?"
            ),
            (
                "ftp://user:/cr3t@proxy.example:3128",
                "Unknown scheme for proxy URL URL('ftp://proxy.example:3128')",
                "cr3t",
            ),
            (
                "user:pa://cr3t@proxy.example:3128",
                "Unknown scheme for proxy URL URL('proxy.example:3128')",
                "pa:",
            ),
            (
                "ftp://us'er:12/cr3t@proxy.example:3128",
                """Unknown scheme for proxy URL URL("ftp://proxy.example:3128")""",
                "cr3t",
            ),
        ],
        ids=[
            "port",
            "port_with_a_quote",
            "ipv4",
            "ipv6",
            "idna",
            "nonprintable",
            "scheme",
            "scheme_with_a_slash_in_the_password",
            "scheme_with_a_hash_in_the_password",
            "scheme_with_a_question_mark_in_the_password",
            "scheme_with_a_password_opening_on_a_slash",
            "scheme_with_no_scheme_and_a_colon_slash_slash",
            "scheme_with_a_quote_in_the_user",
        ],
    )
    async def test_a_proxy_httpx_refuses_is_not_repeated(
        self, call, refused, words, piece, caplog
    ) -> None:
        """buzzkit builds an httpx client for each post, with the proxy the
        environment names; httpx's refusal of a proxy (or a relay URL) repeats
        the piece it cannot read, a piece of the password among them. The
        result's error and the log keep httpx's words, that piece written
        ``***`` and the user information left out."""
        source = _make_source()

        async def post(*_: Any, **__: Any) -> dict[str, Any]:
            httpx.AsyncClient(proxy=refused)
            raise AssertionError(f"httpx took {refused!r}")

        setattr(source.client, _CALLS[call][0], post)
        result = await _CALLS[call][1](BuzzProvider(source))
        assert (result.success, result.error) == (False, words)
        assert words in caplog.text
        assert piece not in caplog.text

    async def test_a_url_component_httpx_refuses_is_not_repeated(self, caplog) -> None:
        """httpx's other words for a non-printable character, naming the URL
        component it is in."""
        source = _make_source()
        source.client.send_message = AsyncMock(
            side_effect=lambda *_: httpx.URL("http://proxy.example", host="s3cr\tet")
        )
        result = await _CALLS["send"][1](BuzzProvider(source))
        assert result.error == (
            "Invalid non-printable ASCII character in URL host component, '***' at position 4."
        )
        assert "\\t" not in caplog.text

    @pytest.mark.parametrize("root", [ROOT, ROOT.upper()])
    async def test_threaded_send_passes_reply_to(self, root) -> None:
        source = _make_source()
        provider = BuzzProvider(source)
        event = _make_event(TextContent(body="in thread")).model_copy(
            update={"channel_data": ChannelData(thread_id=root)}
        )
        result = await provider.send(event, to="chan-uuid")
        assert result.success
        source.client.send_message.assert_awaited_once_with(
            "chan-uuid", "in thread", reply_to=root
        )

    @pytest.mark.parametrize(
        "thread_id", ["root_nostr_id", ROOT[:-1], ROOT + "0", "zz" + ROOT[2:], "\uff10" * 64]
    )
    async def test_a_thread_id_that_is_no_event_id_sends_the_message_alone(
        self, thread_id
    ) -> None:
        """No reply, as for Discord: only 64 hex digits name a Nostr event."""
        source = _make_source()
        event = _make_event(TextContent(body="in thread")).model_copy(
            update={"channel_data": ChannelData(thread_id=thread_id)}
        )
        result = await BuzzProvider(source).send(event, to="chan-uuid")
        assert result.success
        source.client.send_message.assert_awaited_once_with("chan-uuid", "in thread")

    async def test_send_reaction(self) -> None:
        source = _make_source()
        provider = BuzzProvider(source)
        result = await provider.send_reaction("target_evt", "🔥")
        assert result.success
        assert result.provider_message_id == "evt1"
        source.client.react.assert_awaited_once_with("target_evt", "🔥")

    async def test_remove_reaction(self) -> None:
        source = _make_source()
        provider = BuzzProvider(source)
        result = await provider.remove_reaction("reaction_evt")
        assert result.success
        source.client.remove_reaction.assert_awaited_once_with("reaction_evt")

    async def test_reaction_not_ready(self) -> None:
        provider = BuzzProvider(_make_source(client=False))
        assert (await provider.send_reaction("evt", "👍")).error == "buzz_not_ready"


# =============================================================================
# Inbound pipeline integration
# =============================================================================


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


# =============================================================================
# Source lifecycle (fake client, no buzzkit)
# =============================================================================


class FakeBuzzClient:
    """Duck-typed ``buzzkit.BuzzClient`` driving the source's relay loop."""

    #: Class-level so the fixture factory can arm a verified owner before the
    #: source constructs its own client instance.
    verified_owner: str | None = None

    def __init__(self, relay_url: str, secret: str, *, auth_tag: Any = None) -> None:
        self.pubkey_hex = "bot_pubkey"
        self.npub = "npub_bot"
        self.verified_owner_hex: str | None = type(self).verified_owner
        self.close_code: int | None = None
        self.events: list[dict[str, Any]] = []
        self.raise_after: Exception | None = None
        self.subscribe_kinds: Any = "unset"
        self.joined: list[str] = []
        self.left: list[str] = []
        self.presence: list[str] = []
        self.presence_error: Exception | None = None  # raised once, then cleared
        self.released = asyncio.Event()
        self.drained = asyncio.Event()  # every event handed over, waiting on the relay

    async def connect(self) -> None: ...

    async def join_channel(self, channel_id: str) -> dict[str, Any]:
        self.joined.append(channel_id)
        return {"accepted": True, "message": ""}

    async def leave_channel(self, channel_id: str) -> dict[str, Any]:
        self.left.append(channel_id)
        return {"accepted": True, "message": ""}

    async def publish_presence(self, status: str = "online") -> dict[str, Any]:
        if self.presence_error is not None:
            exc, self.presence_error = self.presence_error, None
            raise exc
        self.presence.append(status)
        return {}

    async def subscribe_channel(self, channel_id: str, *, kinds: Any = None) -> Any:
        self.subscribe_kinds = kinds
        for event in self.events:
            yield event
        if self.raise_after is not None:
            exc, self.raise_after = self.raise_after, None
            raise exc
        self.drained.set()
        await self.released.wait()

    async def close(self) -> None:
        self.released.set()


def _stand_in_parse_owner_command(event: dict[str, Any], agent_pubkey_hex: str) -> str | None:
    """Faithful stand-in for ``buzzkit.parse_owner_command`` (tested there)."""
    if event.get("kind") != 9:
        return None
    content = str(event.get("content", "") or "").strip()
    if not content.startswith("!") or content[1:] not in ("shutdown", "cancel", "rotate"):
        return None
    tags = event.get("tags") or []
    mentioned = any(
        isinstance(t, list) and len(t) >= 2 and t[:2] == ["p", agent_pubkey_hex] for t in tags
    )
    return content[1:] if mentioned else None


def _stand_in_verify_event(event_json: str) -> bool:
    """Stand-in for ``buzzkit.verify_event`` (tested there). The fakes carry
    no real signature and pass, except one written "forged", which does not
    verify, and one written "garbled", which does not parse: buzzkit raises
    ``ValueError`` for what it cannot read as a Nostr event."""
    event = json.loads(event_json)
    if not isinstance(event, dict) or event.get("sig") == "garbled":
        raise ValueError("parse event: not a Nostr event")
    return event.get("sig") != "forged"


@pytest.fixture
def buzz_source(monkeypatch):
    """Factory building a BuzzRelaySource wired to a FakeBuzzClient."""
    monkeypatch.setattr(buzz_module, "HAS_BUZZKIT", True)
    monkeypatch.setattr(buzz_module, "BuzzClient", FakeBuzzClient)
    monkeypatch.setattr(buzz_module, "parse_owner_command", _stand_in_parse_owner_command)
    monkeypatch.setattr(buzz_module, "verify_event", _stand_in_verify_event)
    monkeypatch.setattr(buzz_module, "_INITIAL_BACKOFF", 0.01)
    monkeypatch.setattr(FakeBuzzClient, "verified_owner", None)

    def factory(**kwargs):
        config = kwargs.pop(
            "config", BuzzConfig(relay_url="wss://relay", private_key="nsec1secret")
        )
        return buzz_module.BuzzRelaySource(
            config, "buzz-main", relay_channel_id="chan-uuid", **kwargs
        )

    return factory


class _Clock:
    """The ``time`` module as the source reads it, at a time a test sets."""

    def __init__(self) -> None:
        self.now = 1000.0

    def time(self) -> float:
        return self.now

    def monotonic(self) -> float:
        return self.now


class _Waits:
    """The ``asyncio`` module as the source reads it: its waits before a
    reconnect, waits on its stop, recorded and not taken; the source stopped
    at the ``stop_after``-th."""

    def __init__(self, stop_after: int, stop: Callable[[], Any]) -> None:
        self.slept: list[float] = []
        self._stop_after = stop_after
        self._stop = stop

    def __getattr__(self, name: str) -> Any:
        return getattr(asyncio, name)

    async def wait_for(self, waited: Any, timeout: float) -> Any:
        self.slept.append(timeout)
        if len(self.slept) == self._stop_after:
            await self._stop()
        return await asyncio.wait_for(waited, 0)


async def _run_source_once(
    source: Any, settled: Callable[[FakeBuzzClient], bool] = lambda client: True
) -> list[Any]:
    """Run start() until the fake's events are consumed and *settled* holds,
    then stop it."""
    emitted: list[Any] = []

    async def emit(message: Any) -> Any:
        emitted.append(message)

    task = asyncio.create_task(source.start(emit))
    await asyncio.wait_for(source.client.drained.wait(), timeout=2)
    await until(lambda: settled(source.client), timeout=2)
    await source.stop()
    await asyncio.wait_for(task, timeout=2)
    return emitted


async def _first_failure(source, failure: Exception, caplog) -> str | None:
    """The error a source's health names when its first connection fails on
    *failure*, the log captured from WARNING."""
    client = source.client
    connects: list[int] = []
    errors: list[str | None] = []
    close = client.close

    async def connect() -> None:
        connects.append(1)
        if len(connects) == 1:
            raise failure

    async def closing() -> None:
        errors.append((await source.healthcheck()).error)
        await close()

    client.connect = connect
    client.close = closing
    with caplog.at_level("WARNING", logger="roomkit.sources.buzz"):
        await _run_source_once(source)
    return errors[0]


class TestBuzzRelaySourceLifecycle:
    def test_on_event_widens_default_kinds(self, buzz_source) -> None:
        assert buzz_source()._kinds is None
        with_cb = buzz_source(on_event=lambda data: None)
        assert with_cb._kinds == [KIND_STREAM_MESSAGE, KIND_REACTION, KIND_DELETION]
        explicit = buzz_source(kinds=[48100], on_event=lambda data: None)
        assert explicit._kinds == [48100]

    async def test_reactions_go_to_callback_not_pipeline(self, buzz_source) -> None:
        seen: list[dict[str, Any]] = []
        source = buzz_source(on_event=seen.append)
        source.client.events = [
            _event(kind=KIND_REACTION, content="🔥", tags=[["e", "target_id"]]),
            _event(id="msg1", kind=9, content="hello"),
            _event(
                id="own_react",
                kind=KIND_REACTION,
                pubkey="bot_pubkey",
                content="👍",
                tags=[["e", "target_id"]],
            ),
        ]
        emitted = await _run_source_once(source)
        assert [m.external_id for m in emitted] == ["msg1"]
        assert len(seen) == 1
        assert seen[0]["action"] == "add"
        assert seen[0]["emoji"] == "🔥"
        assert seen[0]["channel_id"] == "chan-uuid"

    async def test_async_callback_and_callback_errors_are_contained(self, buzz_source) -> None:
        calls: list[str] = []

        async def boom(data: dict[str, Any]) -> None:
            calls.append(data["action"])
            raise RuntimeError("handler crash")

        source = buzz_source(on_event=boom)
        source.client.events = [
            _event(kind=KIND_REACTION, content="🎉", tags=[["e", "t1"]]),
            _event(id="msg2", kind=9, content="still flowing"),
        ]
        emitted = await _run_source_once(source)
        assert calls == ["add"]
        assert [m.external_id for m in emitted] == ["msg2"]

    async def test_graceful_restart_is_not_an_error(self, buzz_source, caplog) -> None:
        source = buzz_source()
        source.client.raise_after = ConnectionError("gone")
        source.client.close_code = 1012
        with caplog.at_level("INFO", logger="roomkit.sources.buzz"):
            await _run_source_once(source)
        health = await source.healthcheck()
        assert health.error is None
        assert "relay restarting" in caplog.text
        assert "Buzz source buzz-main error" not in caplog.text

    async def test_unexpected_drop_logs_error(self, buzz_source, caplog) -> None:
        source = buzz_source()
        source.client.raise_after = ConnectionError("gone")
        with caplog.at_level("INFO", logger="roomkit.sources.buzz"):
            await _run_source_once(source)
        assert "Buzz source buzz-main error" in caplog.text

    async def test_the_backoff_starts_again_only_after_a_lasting_connection(
        self, buzz_source, monkeypatch
    ) -> None:
        """A connection that ends within 30 s keeps the backoff doubling: a
        relay that accepts the AUTH and then closes is not retried every
        second. One that lasted 30 s, or a graceful restart (1012), starts
        again from the first step; a refused connection doubles it."""
        monkeypatch.setattr(buzz_module, "_INITIAL_BACKOFF", 1.0)
        source = buzz_source(
            config=BuzzConfig(
                relay_url="wss://relay",
                private_key="nsec1secret",
                auto_join=False,
                announce_presence=False,
            )
        )
        client = source.client
        clock = _Clock()
        # Each connection: how long it lasted and its close code, or refused.
        plan = iter([(5.0, None), (5.0, None), (40.0, None), "refused", (5.0, 1012), (5.0, None)])
        connection: Any = None

        async def connect() -> None:
            nonlocal connection
            connection = next(plan)
            client.close_code = None
            if connection == "refused":
                raise ConnectionRefusedError("nothing listens")

        async def subscribe_channel(channel_id: str, *, kinds: Any = None) -> Any:
            lasted, client.close_code = connection
            clock.now += lasted
            raise ConnectionError("gone")
            yield

        client.connect = connect
        client.subscribe_channel = subscribe_channel
        waits = _Waits(stop_after=6, stop=source.stop)
        monkeypatch.setattr(buzz_module, "time", clock)
        monkeypatch.setattr(buzz_module, "asyncio", waits)

        async def emit(message: Any) -> Any: ...

        await asyncio.wait_for(source.start(emit), timeout=2)
        assert waits.slept == [1.0, 2.0, 1.0, 2.0, 1.0, 2.0]

    async def test_stop_ends_the_wait_before_a_reconnect(self, buzz_source, monkeypatch) -> None:
        """A stop while the source waits to connect again ends start() at
        once, stopped, without another attempt (RMK-2408)."""
        monkeypatch.setattr(buzz_module, "_INITIAL_BACKOFF", 30.0)
        source = buzz_source(
            config=BuzzConfig(
                relay_url="wss://relay",
                private_key="nsec1secret",
                auto_join=False,
                announce_presence=False,
            )
        )
        attempts: list[int] = []

        async def connect() -> None:
            attempts.append(len(attempts) + 1)
            raise ConnectionRefusedError("nothing listens")

        source.client.connect = connect
        waiting = asyncio.Event()

        def watch(status: SourceStatus) -> None:
            if status is SourceStatus.RECONNECTING:
                waiting.set()

        source._watch_status(watch)

        async def emit(message: Any) -> Any: ...

        starting = asyncio.create_task(source.start(emit))
        try:
            # RECONNECTING and the wait it starts are one step of the source.
            await asyncio.wait_for(waiting.wait(), 1)
            await source.stop()
            await asyncio.wait_for(starting, 1)
        finally:
            starting.cancel()
            await asyncio.gather(starting, return_exceptions=True)

        assert attempts == [1]
        assert source.status is SourceStatus.STOPPED

    @pytest.mark.parametrize("closed", ["before_auth", "once_connected", "subscription_ended"])
    async def test_a_deleted_community_stops_the_source(self, buzz_source, closed) -> None:
        """Block's relay closes with 1008 only when the community is deleted:
        the source stops in error, where it reconnected for ever."""
        source = buzz_source()
        client = source.client
        connects: list[int] = []

        async def connect() -> None:
            connects.append(1)
            if closed == "before_auth":
                client.close_code = 1008
                raise RuntimeError("connection closed before NIP-42 auth completed (code 1008)")

        client.connect = connect
        if closed == "once_connected":
            client.close_code = 1008
            client.raise_after = ConnectionError("gone")
        if closed == "subscription_ended":
            # buzzkit ends the subscription without an exception when the
            # socket closes: its reader queues a final "closed".
            async def subscribe_channel(channel_id: str, *, kinds: Any = None) -> Any:
                client.close_code = 1008
                return
                yield

            client.subscribe_channel = subscribe_channel

        async def emit(message: Any) -> Any: ...

        await asyncio.wait_for(source.start(emit), timeout=2)
        health = await source.healthcheck()
        assert (health.status, health.error) == (
            SourceStatus.ERROR,
            "community deleted (close 1008)",
        )
        assert len(connects) == 1

    @pytest.mark.parametrize(
        ("failure", "words"),
        [
            (TimeoutError(), "TimeoutError"),
            (
                InvalidProxy("http://user:secret@127.0.0.1:9/path", "path is meaningless"),
                "http://127.0.0.1:9/path isn't a valid proxy: path is meaningless",
            ),
            (
                InvalidProxy("http://secret@127.0.0.1:9", "username provided without password"),
                "http://127.0.0.1:9 isn't a valid proxy: username provided without password",
            ),
            (
                InvalidProxy("user:secret@proxy.local:3128", "scheme user isn't supported"),
                "proxy.local:3128 isn't a valid proxy: scheme user isn't supported",
            ),
            (
                InvalidProxy("http://user:se/secret@proxy.local:3128", "path is meaningless"),
                "http://proxy.local:3128 isn't a valid proxy: path is meaningless",
            ),
            (
                InvalidProxy("http://user:se\tcret@proxy.local:3128/p", "path is meaningless"),
                "http://proxy.local:3128/p isn't a valid proxy: path is meaningless",
            ),
            (
                InvalidProxy("user:secret://x@proxy.local:3128", "scheme user isn't supported"),
                "proxy.local:3128 isn't a valid proxy: scheme user isn't supported",
            ),
            (
                InvalidProxy("http://user:se/secret", "path is meaningless"),
                "http://*** isn't a valid proxy: path is meaningless",
            ),
            (
                InvalidProxy("user:secret", "scheme user isn't supported"),
                "*** isn't a valid proxy: scheme user isn't supported",
            ),
            (
                InvalidProxy("user:secret://x", "scheme user isn't supported"),
                "*** isn't a valid proxy: scheme user isn't supported",
            ),
            (
                InvalidProxy("user:12/secret", "scheme user isn't supported"),
                "*** isn't a valid proxy: scheme user isn't supported",
            ),
            (
                InvalidProxy("user:12?secret", "scheme user isn't supported"),
                "*** isn't a valid proxy: scheme user isn't supported",
            ),
            (
                InvalidProxy("proxy.local:3128", "scheme proxy.local isn't supported"),
                "proxy.local:3128 isn't a valid proxy: scheme proxy.local isn't supported",
            ),
            (
                InvalidProxy(
                    proxy="http://user:secret@127.0.0.1:9/path", msg="path is meaningless"
                ),
                "http://127.0.0.1:9/path isn't a valid proxy: path is meaningless",
            ),
            (
                InvalidURI(
                    "ws://user:secret@relay.local/#f", "fragment identifier is meaningless"
                ),
                "ws://relay.local/#f isn't a valid URI: fragment identifier is meaningless",
            ),
            (
                InvalidURI(
                    "wss://user:se#secret@relay.local", "fragment identifier is meaningless"
                ),
                "wss://relay.local isn't a valid URI: fragment identifier is meaningless",
            ),
            (
                InvalidURI("wss://user:secret#f", "fragment identifier is meaningless"),
                "wss://*** isn't a valid URI: fragment identifier is meaningless",
            ),
            (
                InvalidURI("wss://relay.local#f", "fragment identifier is meaningless"),
                "wss://relay.local#f isn't a valid URI: fragment identifier is meaningless",
            ),
            (
                SecurityError("cannot follow redirect to non-secure URI ws://user:secret@h/x"),
                "cannot follow redirect to non-secure URI ws://h/x",
            ),
            (
                SecurityError("cannot follow redirect to non-secure URI ws://u:a@secret@h/x"),
                "cannot follow redirect to non-secure URI ws://h/x",
            ),
            (
                ValueError("Port could not be cast to integer value as 'secret'"),
                "Port could not be cast to integer value as '***'",
            ),
            (
                ValueError(
                    "netloc 'user:se\uff20cret@proxy.local:3128' contains invalid characters "
                    "under NFKC normalization"
                ),
                "netloc '***' contains invalid characters under NFKC normalization",
            ),
            (
                _urllib_refusal("wss://user:se'cret\uff20x@relay.local"),
                "netloc '***' contains invalid characters under NFKC normalization",
            ),
            (
                _urllib_refusal("http://user:se'c\uff1aret@proxy.local:3128"),
                "netloc '***' contains invalid characters under NFKC normalization",
            ),
            (
                _urllib_refusal("wss://user:se\uff20cret@relay.local\\"),
                "netloc '***' contains invalid characters under NFKC normalization",
            ),
            (
                InvalidURI("ws://[::1]/relay#f", "fragment identifier is meaningless"),
                "ws://[::1]/relay#f isn't a valid URI: fragment identifier is meaningless",
            ),
            (
                InvalidURI("ws://[::1]:7777/relay#f", "fragment identifier is meaningless"),
                "ws://*** isn't a valid URI: fragment identifier is meaningless",
            ),
            (
                _urllib_refusal("http://[user:secret]"),
                "'***' does not appear to be an IPv4 or IPv6 address",
            ),
            (
                _urllib_refusal("wss://user:se@[c:secret]/"),
                "'***' does not appear to be an IPv4 or IPv6 address",
            ),
            (
                RuntimeError(
                    "relay refused: 'c:secret' does not appear to be an IPv4 or IPv6 address"
                ),
                "relay refused: '***' does not appear to be an IPv4 or IPv6 address",
            ),
            # http.client writes a port between bare quotes (RMK-2497).
            (
                RuntimeError("NIP-42 auth rejected: nonnumeric port: 'se'cret'"),
                "NIP-42 auth rejected: nonnumeric port: '***'",
            ),
            (
                RuntimeError("NIP-42 auth rejected: nonnumeric port: 'secret\\'"),
                "NIP-42 auth rejected: nonnumeric port: '***'",
            ),
        ],
        ids=[
            "an_unanswered_auth",
            "a_proxy_with_credentials",
            "a_proxy_with_a_user",
            "a_proxy_with_no_scheme",
            "a_proxy_with_a_slash_in_its_password",
            "a_proxy_with_a_tab_in_its_password",
            "a_proxy_with_no_scheme_and_a_colon_slash_slash",
            "a_proxy_with_no_host_and_a_slash_in_its_password",
            "a_proxy_with_no_scheme_and_no_host",
            "a_proxy_with_no_host_and_a_colon_slash_slash",
            "a_proxy_with_no_host_and_a_password_whose_head_reads_as_a_port",
            "a_proxy_with_no_scheme_and_a_question_mark_in_its_password",
            "a_proxy_with_no_scheme_and_no_credentials",
            "a_proxy_refused_with_keywords",
            "a_relay_with_credentials",
            "a_relay_with_a_hash_in_its_password",
            "a_relay_with_no_host_and_a_hash_in_its_password",
            "a_relay_with_no_credentials_and_a_fragment",
            "a_redirect_with_credentials",
            "a_redirect_with_an_at_in_its_password",
            "a_proxy_with_no_host",
            "a_proxy_with_a_fullwidth_at_in_its_password",
            "a_relay_with_a_quote_and_a_fullwidth_at_in_its_password",
            "a_proxy_with_a_quote_and_a_fullwidth_colon_in_its_password",
            "a_relay_whose_authority_ends_in_a_backslash",
            "a_relay_at_an_ipv6_address_with_a_fragment",
            "a_relay_at_an_ipv6_address_and_a_port_with_a_fragment",
            "a_proxy_whose_credentials_are_in_brackets",
            "a_relay_with_an_at_and_a_bracket_in_its_password",
            "a_failure_whose_words_name_a_host_as_no_address",
            "a_failure_whose_words_name_a_port_with_a_quote",
            "a_failure_whose_words_name_a_port_with_a_closing_backslash",
        ],
    )
    async def test_a_failure_is_named_in_the_health_and_the_log(
        self, buzz_source, caplog, failure, words
    ) -> None:
        """A failure with no words (buzzkit's TimeoutError) is named by its
        type; a proxy or a relay URL websockets refuses, or a redirect it will
        not follow, is named without its user information, its password among
        it: the error is logged, and a host may show it."""
        error = await _first_failure(buzz_source(), failure, caplog)
        assert error == words
        assert f"Buzz source buzz-main error: {words}" in caplog.text
        assert "secret" not in caplog.text
        assert "cret" not in words

    @pytest.mark.parametrize("stopped_during", ["the_auth", "the_auth_s_answer", "the_join"])
    async def test_a_stop_during_the_connection_says_no_status_after_it(
        self, buzz_source, caplog, stopped_during
    ) -> None:
        """A stop that comes while the connection is made ends the source with
        no status after it, and nothing in the log: not the error of the AUTH
        the stop's close cut, nor the connection the AUTH's answer completes,
        nor the join the stop's close failed. Nothing is subscribed to."""
        source = buzz_source()
        client = source.client
        statuses: list[SourceStatus] = []
        source._watch_status(statuses.append)
        reached = asyncio.Event()
        stop_asked = asyncio.Event()

        async def connect() -> None:
            if stopped_during == "the_join":
                return
            reached.set()
            if stopped_during == "the_auth":
                await client.released.wait()  # the stop's close
                raise RuntimeError("connection closed before NIP-42 auth completed (code None)")
            await stop_asked.wait()

        async def join_channel(channel_id: str) -> dict[str, Any]:
            reached.set()
            await client.released.wait()  # unanswered, until the stop's close
            raise RuntimeError("connection closed before the relay answered (code None)")

        async def emit(message: Any) -> Any: ...

        client.connect = connect
        client.join_channel = join_channel
        task = asyncio.create_task(source.start(emit))
        await asyncio.wait_for(reached.wait(), timeout=2)
        with caplog.at_level("INFO", logger="roomkit.sources.buzz"):
            stopping = asyncio.create_task(source.stop())
            await asyncio.wait_for(source._stop_event.wait(), timeout=2)
            stop_asked.set()
            await asyncio.wait_for(stopping, timeout=2)
            await asyncio.wait_for(task, timeout=2)
        assert [r.getMessage() for r in caplog.records] == ["Buzz source buzz-main stopped"]
        connected = [SourceStatus.CONNECTED] if stopped_during == "the_join" else []
        assert statuses == [SourceStatus.CONNECTING, *connected]
        health = await source.healthcheck()
        assert (health.status, health.error) == (SourceStatus.STOPPED, None)
        assert client.subscribe_kinds == "unset"
        assert client.presence == ["offline"]

    async def test_a_stop_during_the_opening_handshake_closes_what_it_opens(
        self, buzz_source
    ) -> None:
        """A stop during the opening handshake has no socket to close yet: the
        connection the handshake opens after it is closed by the starting
        loop, which neither joins nor subscribes."""
        source = buzz_source()
        client = source.client
        calls: list[str] = []
        opening = asyncio.Event()
        stopped = asyncio.Event()

        async def connect() -> None:
            opening.set()
            await stopped.wait()  # the handshake ends once the stop returned
            calls.append("open")

        async def closing() -> None:
            calls.append("close")

        async def emit(message: Any) -> Any: ...

        client.connect = connect
        client.close = closing
        task = asyncio.create_task(source.start(emit))
        await asyncio.wait_for(opening.wait(), timeout=2)
        await source.stop()
        stopped.set()
        await asyncio.wait_for(task, timeout=2)
        assert calls == ["close", "open", "close"]
        assert (client.joined, client.subscribe_kinds) == ([], "unset")

    async def test_a_start_cancelled_twice_during_the_join_ends_the_join(
        self, buzz_source
    ) -> None:
        """A second cancellation of the source's run, while the first is
        tearing the join down, still ends the join: none is left waiting for
        its answer, read by no one."""
        source = buzz_source()
        client = source.client
        joining = asyncio.Event()
        ended: list[str] = []

        async def join_channel(channel_id: str) -> dict[str, Any]:
            joining.set()
            try:
                await asyncio.Event().wait()  # the relay never answers
            finally:
                ended.append("join")
            return {}

        async def emit(message: Any) -> Any: ...

        client.join_channel = join_channel
        task = asyncio.create_task(source.start(emit))
        await asyncio.wait_for(joining.wait(), timeout=2)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert ended == ["join"]

    async def test_a_deleted_community_after_a_stop_is_the_stop_s_end(self, buzz_source) -> None:
        """A relay that closes with 1008 once a stop is asked ends the source as
        the stop does: its end listener is not told, which tells only of an
        end no stop asked for."""
        source = buzz_source()
        client = source.client
        ended: list[int] = []
        source._watch_end(lambda: ended.append(1))

        async def subscribe_channel(channel_id: str, *, kinds: Any = None) -> Any:
            await source.stop()
            client.close_code = 1008
            return
            yield

        async def emit(message: Any) -> Any: ...

        client.subscribe_channel = subscribe_channel
        await asyncio.wait_for(source.start(emit), timeout=2)
        health = await source.healthcheck()
        assert (ended, health.status, health.error) == ([], SourceStatus.STOPPED, None)

    async def test_leave_on_stop_opt_in(self, buzz_source) -> None:
        source = buzz_source()
        await source.stop()
        assert source.client.left == []
        config = BuzzConfig(relay_url="wss://relay", private_key="nsec1x", leave_on_stop=True)
        leaving = buzz_source(config=config)
        await leaving.stop()
        assert leaving.client.left == ["chan-uuid"]

    async def test_presence_failure_retries_next_beat(
        self, buzz_source, monkeypatch, caplog
    ) -> None:
        """One failed heartbeat must not silently kill the presence loop."""
        monkeypatch.setattr(buzz_module, "_PRESENCE_INTERVAL", 0.01)
        source = buzz_source()
        source.client.presence_error = ConnectionError("beat lost")
        with caplog.at_level("WARNING", logger="roomkit.sources.buzz"):
            await _run_source_once(source, lambda client: "online" in client.presence)
        # The first beat failed, later beats landed ("online"), then stop()
        # published "offline" — the loop survived the failure.
        assert "online" in source.client.presence
        assert "retrying next beat" in caplog.text

    async def test_stop_publishes_offline(self, buzz_source) -> None:
        """A deliberate stop flips presence to offline instead of lapsing by TTL."""
        source = buzz_source()
        await _run_source_once(source, lambda client: bool(client.presence))
        assert source.client.presence[0] == "online"
        assert source.client.presence[-1] == "offline"

    async def test_a_stop_during_the_join_closes_the_connection_after_its_goodbye(
        self, buzz_source
    ) -> None:
        """The starting loop, which the stop cuts out of the join, leaves the
        connection to the stop: it is closed once the goodbye is said, not
        under it."""
        source = buzz_source()
        client = source.client
        calls: list[str] = []
        joining = asyncio.Event()
        answered = asyncio.Event()
        close = client.close

        async def join_channel(channel_id: str) -> dict[str, Any]:
            joining.set()
            await asyncio.Event().wait()  # the relay never answers
            return {}

        async def publish_presence(status: str = "online") -> dict[str, Any]:
            calls.append(status)
            await answered.wait()
            calls.append(f"{status} answered")
            return {}

        async def closing() -> None:
            calls.append("close")
            await close()

        async def emit(message: Any) -> Any: ...

        client.join_channel = join_channel
        client.publish_presence = publish_presence
        client.close = closing
        task = asyncio.create_task(source.start(emit))
        await asyncio.wait_for(joining.wait(), timeout=2)
        stopping = asyncio.create_task(source.stop())
        await asyncio.wait_for(task, timeout=2)
        answered.set()
        await asyncio.wait_for(stopping, timeout=2)
        assert calls == ["offline", "offline answered", "close"]

    async def test_a_stop_cancelled_during_its_goodbye_closes_the_connection(
        self, buzz_source
    ) -> None:
        """The connection is the stop's to close, the starting loop leaving it
        alone once a stop is asked: a stop cancelled while it says goodbye
        still closes it."""
        source = buzz_source()
        client = source.client
        saying = asyncio.Event()

        async def publish_presence(status: str = "online") -> dict[str, Any]:
            saying.set()
            await asyncio.Event().wait()  # the relay never answers
            return {}

        client.publish_presence = publish_presence
        stopping = asyncio.create_task(source.stop())
        await asyncio.wait_for(saying.wait(), timeout=2)
        stopping.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stopping
        assert client.released.is_set()

    async def test_no_offline_when_presence_disabled(self, buzz_source) -> None:
        config = BuzzConfig(relay_url="wss://relay", private_key="nsec1x", announce_presence=False)
        source = buzz_source(config=config)
        await _run_source_once(source)
        assert source.client.presence == []


OWNER = "a" * 64


def _owner_event(
    content: str, *, pubkey: str = OWNER, id: str = "cmd1", created_at: int | None = None
) -> dict[str, Any]:
    # Fresh by default: commands older than the source's start are stale
    # (replay protection) and deliberately ignored.
    return _event(
        id=id,
        kind=9,
        pubkey=pubkey,
        content=content,
        tags=[["p", "bot_pubkey"]],
        created_at=created_at if created_at is not None else int(time.time()) + 5,
    )


class TestInboundVerification:
    """Every event the relay hands over is checked (id and signature) before
    anything reads it, as buzz-acp does: the relay is not trusted."""

    @pytest.mark.parametrize("sig", ["forged", "garbled"])
    async def test_an_event_that_does_not_verify_is_dropped(
        self, buzz_source, sig, caplog
    ) -> None:
        seen: list[dict[str, Any]] = []
        config = BuzzConfig(relay_url="wss://relay", private_key="nsec1x", owner_pubkey=OWNER)
        source = buzz_source(config=config, on_event=seen.append)
        source.client.events = [
            {**_owner_event("!shutdown"), "sig": sig},
            _event(id="fake_msg", sig=sig),
            _event(id="fake_react", kind=KIND_REACTION, content="🔥", tags=[["e", "t1"]], sig=sig),
            [sig, "no object"],
            _event(id="real_msg"),
        ]
        with caplog.at_level("WARNING", logger="roomkit.sources.buzz"):
            # Returns only once the test stops the source: the forged
            # !shutdown did not stop it.
            emitted = await _run_source_once(source)
        assert [m.external_id for m in emitted] == ["real_msg"]
        assert seen == []
        assert caplog.text.count("does not verify") == 4

    async def test_a_signed_event_passes_and_an_altered_one_is_dropped(
        self, buzz_source, monkeypatch
    ) -> None:
        """With buzzkit's own check: a message signed by its author reaches
        the pipeline; the owner's signed !shutdown, its time moved forward
        to pass as fresh, no longer verifies and stops nothing; the agent's
        own message, echoed with its id and author upper-cased (which still
        verifies), is still the agent's own and is not read."""
        buzzkit = pytest.importorskip("buzzkit")
        monkeypatch.setattr(buzz_module, "verify_event", buzzkit.verify_event)
        monkeypatch.setattr(buzz_module, "parse_owner_command", buzzkit.parse_owner_command)
        owner_secret, _, owner_hex = buzzkit.generate_keypair()
        author_secret, _, _ = buzzkit.generate_keypair()
        agent_secret, _, agent_hex = buzzkit.generate_keypair()
        channel = "6f1c1d0e-8a8e-4c1f-9d3e-0b6f0d6c2a11"
        signed = json.loads(buzzkit.build_message_event(author_secret, channel, "hello"))
        command = json.loads(
            buzzkit.build_message_event(owner_secret, channel, "!shutdown", [agent_hex])
        )
        altered = {**command, "created_at": int(time.time()) + 5}
        own = json.loads(buzzkit.build_message_event(agent_secret, channel, "my own reply"))
        echoed = {**own, "id": own["id"].upper(), "pubkey": own["pubkey"].upper()}
        config = BuzzConfig(relay_url="wss://relay", private_key="nsec1x", owner_pubkey=owner_hex)
        source = buzz_source(config=config)
        source.client.pubkey_hex = agent_hex
        source.client.events = [altered, echoed, signed]
        emitted = await _run_source_once(source)
        assert [m.external_id for m in emitted] == [signed["id"]]


class TestOwnerCommands:
    def _owned(self, buzz_source, **kwargs):
        config = BuzzConfig(relay_url="wss://relay", private_key="nsec1x", owner_pubkey=OWNER)
        return buzz_source(config=config, **kwargs)

    async def test_owner_shutdown_stops_the_source_and_never_reaches_the_pipeline(
        self, buzz_source
    ) -> None:
        source = self._owned(buzz_source)
        source.client.events = [_owner_event("!shutdown")]
        emitted: list[Any] = []

        async def emit(message: Any) -> Any:
            emitted.append(message)

        # No external stop(): the source must terminate ITSELF on the command.
        await asyncio.wait_for(source.start(emit), timeout=2)
        assert emitted == []
        assert source.client.presence[-1] == "offline"

    async def test_non_owner_shutdown_is_a_regular_message(self, buzz_source) -> None:
        source = self._owned(buzz_source)
        source.client.events = [_owner_event("!shutdown", pubkey="c" * 64)]
        emitted = await _run_source_once(source)
        assert [m.external_id for m in emitted] == ["cmd1"]

    async def test_commands_are_inert_without_a_provable_owner(self, buzz_source) -> None:
        source = buzz_source()  # no auth_tag, no owner_pubkey
        source.client.events = [_owner_event("!shutdown")]
        emitted = await _run_source_once(source)
        assert [m.external_id for m in emitted] == ["cmd1"]

    async def test_commands_are_inert_when_disabled(self, buzz_source) -> None:
        config = BuzzConfig(
            relay_url="wss://relay",
            private_key="nsec1x",
            owner_pubkey=OWNER,
            obey_owner_commands=False,
        )
        source = buzz_source(config=config)
        source.client.events = [_owner_event("!shutdown")]
        emitted = await _run_source_once(source)
        assert [m.external_id for m in emitted] == ["cmd1"]

    async def test_verified_auth_tag_owner_wins_over_config(
        self, buzz_source, monkeypatch
    ) -> None:
        monkeypatch.setattr(FakeBuzzClient, "verified_owner", "b" * 64)
        source = self._owned(buzz_source)  # config says OWNER, attestation says b*64
        source.client.events = [_owner_event("!shutdown")]  # from OWNER: not the proven owner
        emitted = await _run_source_once(source)
        assert [m.external_id for m in emitted] == ["cmd1"]

    async def test_callback_owns_every_command_including_shutdown(self, buzz_source) -> None:
        seen: list[str] = []

        async def on_cmd(command: str, event: dict[str, Any]) -> None:
            seen.append(command)

        source = self._owned(buzz_source, on_owner_command=on_cmd)
        source.client.events = [
            _owner_event("!cancel", id="c1"),
            _owner_event("!rotate", id="c2"),
            _owner_event("!shutdown", id="c3"),
            _event(id="msg1", kind=9, content="hello"),
        ]
        # The callback replaces the self-stop, so the source keeps running
        # until _run_source_once stops it — and the plain message still flows.
        emitted = await _run_source_once(source)
        assert seen == ["cancel", "rotate", "shutdown"]
        assert [m.external_id for m in emitted] == ["msg1"]

    async def test_cancel_and_rotate_are_consumed_without_callback(self, buzz_source) -> None:
        source = self._owned(buzz_source)
        source.client.events = [
            _owner_event("!cancel", id="c1"),
            _event(id="msg1", kind=9, content="still here"),
        ]
        emitted = await _run_source_once(source)
        assert [m.external_id for m in emitted] == ["msg1"]

    async def test_replayed_stale_shutdown_is_ignored(self, buzz_source, caplog) -> None:
        """A !shutdown replayed from relay history must not kill a fresh start.

        The relay replays recent stored events on every (re)subscribe; an
        owner command issued before this start is consumed without action —
        neither obeyed nor forwarded to the pipeline (live-found bug: every
        restart died instantly until the command aged out of replay).
        """
        source = self._owned(buzz_source)
        source.client.events = [
            _owner_event("!shutdown", id="old", created_at=int(time.time()) - 300),
            _event(id="msg1", kind=9, content="still alive"),
        ]
        with caplog.at_level("INFO", logger="roomkit.sources.buzz"):
            emitted = await _run_source_once(source)
        assert [m.external_id for m in emitted] == ["msg1"]
        assert "stale owner command" in caplog.text
        assert source.client.presence[-1] == "offline"  # stopped by the test, not the command

    async def test_command_issued_after_start_is_honored_on_replay(self, buzz_source) -> None:
        """A !shutdown issued while disconnected still stops the agent when
        the reconnect replays it: created_at >= the source's start time."""
        source = self._owned(buzz_source)
        source.client.events = [_owner_event("!shutdown", created_at=int(time.time()) + 30)]
        emitted: list[Any] = []

        async def emit(message: Any) -> Any:
            emitted.append(message)

        await asyncio.wait_for(source.start(emit), timeout=2)
        assert emitted == []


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


class TestBuzzAgent:
    def _agent(self, buzz_source, **agent_kwargs):
        from roomkit import RoomKit

        config = BuzzConfig(relay_url="wss://relay", private_key="nsec1x", owner_pubkey=OWNER)
        source = buzz_source(config=config)
        kit = RoomKit()
        return kit, source, BuzzAgent(kit, [source], **agent_kwargs)

    def test_constructor_validates(self, buzz_source) -> None:
        from roomkit import RoomKit

        with pytest.raises(ValueError, match="at least one source"):
            BuzzAgent(RoomKit(), [])
        source = buzz_source()
        with pytest.raises(ValueError, match="positive"):
            BuzzAgent(RoomKit(), [source], exit_after_inactivity=0)

    async def test_owner_shutdown_closes_everything(self, buzz_source) -> None:
        kit, source, agent = self._agent(buzz_source)
        source.client.events = [_owner_event("!shutdown")]
        cause = await asyncio.wait_for(agent.run(), timeout=2)
        assert cause is BuzzAgentStopCause.OWNER_SHUTDOWN
        assert kit._closed is True
        assert source.client.presence[-1] == "offline"
        with pytest.raises(RuntimeError, match="single-shot"):
            await agent.run()

    async def test_inactivity_reaps_a_quiet_agent(self, buzz_source, monkeypatch) -> None:
        import roomkit.providers.buzz.agent as agent_module

        monkeypatch.setattr(agent_module, "_INACTIVITY_CHECK_CAP", 0.005)
        kit, source, agent = self._agent(buzz_source, exit_after_inactivity=0.02)
        cause = await asyncio.wait_for(agent.run(), timeout=2)
        assert cause is BuzzAgentStopCause.INACTIVITY
        assert kit._closed is True

    def _agent_and_a_deleted_community(self, buzz_source):
        """An agent over two sources; the first one's relay closes with
        1008 (the community is deleted) once connected."""
        config = BuzzConfig(relay_url="wss://relay", private_key="nsec1x", owner_pubkey=OWNER)
        deleted = buzz_source(config=config)
        deleted.client.close_code = 1008
        deleted.client.raise_after = ConnectionError("gone")
        other = BuzzRelaySource(config, "buzz-other", relay_channel_id="chan-other")
        kit = RoomKit()
        return kit, deleted, other, BuzzAgent(kit, [deleted, other])

    async def test_a_source_that_ends_by_itself_stops_the_agent(self, buzz_source) -> None:
        """A deleted community (close 1008) ends its source: the agent stops
        through the same graceful path, its other sources included, instead
        of serving on without it."""
        kit, _, other, agent = self._agent_and_a_deleted_community(buzz_source)
        cause = await asyncio.wait_for(agent.run(), timeout=2)
        assert cause is BuzzAgentStopCause.SOURCE_ENDED
        assert kit._closed is True
        assert other.client.presence[-1] == "offline"

    async def test_a_source_may_tell_its_end_from_another_thread(
        self, buzz_source, monkeypatch
    ) -> None:
        """A source driven from a thread of its own (a native binding) tells
        its end there: the agent takes the stop on its loop, the only place
        its asyncio.Event may be set."""
        kit, deleted, _, agent = self._agent_and_a_deleted_community(buzz_source)
        deleted.client.close_code = None
        deleted.client.raise_after = None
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

    async def test_cancel_and_rotate_pass_through_and_shutdown_stays_ours(
        self, buzz_source
    ) -> None:
        seen: list[str] = []
        kit, source, agent = self._agent(buzz_source, on_owner_command=lambda c, e: seen.append(c))
        source.client.events = [
            _owner_event("!cancel", id="c1"),
            _owner_event("!rotate", id="c2"),
            _owner_event("!shutdown", id="c3"),
        ]
        cause = await asyncio.wait_for(agent.run(), timeout=2)
        assert seen == ["cancel", "rotate"]
        assert cause is BuzzAgentStopCause.OWNER_SHUTDOWN

    async def test_takes_over_an_existing_callback_with_a_warning(
        self, buzz_source, caplog
    ) -> None:
        kit, source, agent = self._agent(buzz_source)
        source.on_owner_command = lambda c, e: None
        source.client.events = [_owner_event("!shutdown")]
        with caplog.at_level("WARNING", logger="roomkit.providers.buzz.agent"):
            await asyncio.wait_for(agent.run(), timeout=2)
        assert "takes over on_owner_command" in caplog.text

    async def test_a_failed_startup_still_releases_what_it_started(self, buzz_source) -> None:
        """A source that will not attach must not leave the agent half-alive.

        Two sources on one channel_id: the first attaches, the second raises.
        Everything acquired before that — signal handlers, the inactivity
        reaper, the attached source, the kit itself — has to come back down.
        """
        import signal

        from roomkit import RoomKit
        from roomkit.core.exceptions import SourceAlreadyAttachedError

        config = BuzzConfig(relay_url="wss://relay", private_key="nsec1x", owner_pubkey=OWNER)
        first, second = buzz_source(config=config), buzz_source(config=config)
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
