"""Tests for the generic HTTP webhook provider."""

from __future__ import annotations

import hashlib
import hmac
import json
import sys
from typing import Any
from urllib.parse import urlsplit

import httpx
import httpx2
import pytest
from pydantic import ValidationError

from roomkit import HTTPChannel, InboundMessage, RoomKit, WebSocketChannel
from roomkit.models.enums import ChannelType
from roomkit.models.event import EventSource, RoomEvent, TextContent
from roomkit.providers.http.config import HTTPProviderConfig
from roomkit.providers.http.provider import WebhookHTTPProvider
from roomkit.providers.http.webhook import parse_http_webhook
from tests.test_providers.sms_wire import SMSWire
from tests.test_providers.sms_wire import requires_sms as requires_native


def _make_event(body: str = "hello") -> RoomEvent:
    return RoomEvent(
        room_id="r1",
        source=EventSource(channel_id="ch1", channel_type=ChannelType.WEBHOOK),
        content=TextContent(body=body),
    )


@pytest.fixture
def endpoint(monkeypatch: pytest.MonkeyPatch, sms_wire: SMSWire) -> SMSWire:
    """Deliver to a local webhook after the normal public address checks."""
    from roomkit_providers import _native

    port = urlsplit(sms_wire.url).port

    def create(vendor: str, config: str, secrets: Any, transport: bool = False) -> Any:
        assert not transport
        return _native._http_replaying(vendor, config, secrets, "{}", "127.0.0.1", port)

    monkeypatch.setattr(_native, "http_provider", create)
    return sms_wire


class TestWebhookHTTPProvider:
    @requires_native
    async def test_send_success(self, endpoint: SMSWire) -> None:
        config = HTTPProviderConfig(
            webhook_url="https://93.184.216.34/hook",
            headers={"Authorization": "Bearer tok123"},
            secret="test-key",
        )
        endpoint.reply({"message_id": "msg-001"})
        provider = WebhookHTTPProvider(config)
        endpoint.providers.append(provider)
        result = await provider.send(_make_event(), to="user-123")
        assert result.success and result.provider_message_id == "msg-001"
        [request] = endpoint.requests
        assert request.url.path == "/hook"
        assert json.loads(request.content) == {
            "recipient_id": "user-123",
            "channel_id": "ch1",
            "room_id": "r1",
            "content": {"type": "text", "body": "hello"},
            "metadata": {},
        }
        assert request.headers["Authorization"] == "Bearer tok123"
        assert request.headers["Content-Type"] == "application/json"
        expected = hmac.new(b"test-key", request.content, hashlib.sha256).hexdigest()
        assert request.headers["X-RoomKit-Signature"] == expected

    @requires_native
    async def test_native_subclass_overrides_and_lifetime(self, endpoint: SMSWire) -> None:
        class Settings(HTTPProviderConfig):
            label: str = "news"

        class Shaped(WebhookHTTPProvider):
            def build_payload(self, event: RoomEvent, to: str, text: str) -> dict[str, Any]:
                return {"text": super().build_payload(event, to, text)["content"]["body"]}

            def build_headers(self, body: str) -> dict[str, str]:
                return {**super().build_headers(body), "X-Label": self.config.label}

        config = Settings(webhook_url="https://93.184.216.34/hook")
        endpoint.reply({"message_id": "42"})
        provider = Shaped(config)
        assert provider.config is config
        try:
            result = await provider.send(_make_event(), to="user")
        finally:
            await provider.close()
        assert result.success
        with pytest.raises(RuntimeError):
            await provider.send(_make_event(), to="user")
        [request] = endpoint.requests
        assert request.headers["X-Label"] == "news"
        assert json.loads(request.content) == {"text": "hello"}

    @requires_native
    @pytest.mark.parametrize(("status", "retryable"), [(403, False), (429, True), (500, True)])
    async def test_send_http_error(self, endpoint: SMSWire, status: int, retryable: bool) -> None:
        endpoint.reply({}, status)
        provider = WebhookHTTPProvider(
            HTTPProviderConfig(webhook_url="https://93.184.216.34/hook")
        )
        endpoint.providers.append(provider)
        result = await provider.send(_make_event(), to="user-123")
        assert not result.success and result.metadata["retryable"] is retryable
        if status == 500:
            assert result.error == "http_500"
        assert len(endpoint.requests) == 1

    async def test_send_goes_through_the_transport_handed_in(self) -> None:
        """The caller's transport carries the POST: the seam for an outbound policy."""
        seen: list[httpx2.Request] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            seen.append(request)
            return httpx2.Response(200, json={"message_id": "msg-002"})

        config = HTTPProviderConfig(webhook_url="https://93.184.216.34/hook")
        provider = WebhookHTTPProvider(config, transport=httpx2.MockTransport(handler))
        try:
            result = await provider.send(_make_event(), to="user-123")
        finally:
            await provider.close()

        assert result.success is True
        assert result.provider_message_id == "msg-002"
        assert [str(request.url) for request in seen] == ["https://93.184.216.34/hook"]
        assert json.loads(seen[0].content)["content"]["body"] == "hello"

    def test_an_httpx_transport_is_refused_naming_the_provider(self) -> None:
        """The client is an httpx2 one: an httpx transport would let the POST
        out, then fail on the answer with a bare ``AssertionError``."""
        never = httpx.MockTransport(lambda _: pytest.fail("a refused transport sends nothing"))
        config = HTTPProviderConfig(webhook_url="https://93.184.216.34/hook")

        with pytest.raises(
            TypeError,
            match=r"httpx transport \(MockTransport\), and WebhookHTTPProvider runs on httpx2: "
            r"build it on httpx2\.AsyncBaseTransport instead",
        ):
            WebhookHTTPProvider(config, transport=never)

    @pytest.mark.parametrize(
        ("answer", "message_id"),
        [
            (b'{"message_id": "m-1"}', "m-1"),
            (b'{"message_id": 42}', "42"),
            (b'{"message_id": 4.5}', "4.5"),
            (b'{"message_id": true}', None),
            (b'{"message_id": null}', None),
            (b'{"message_id": {"id": "m-1"}}', None),
            (b'{"message_id": ["m-1"]}', None),
            (b"[1, 2]", None),
            (b'"ok"', None),
            (b"7", None),
            (b"done", None),
        ],
    )
    async def test_a_delivered_message_succeeds_whatever_the_answer_says(
        self, answer: bytes, message_id: str | None
    ) -> None:
        """A 2xx answer means the webhook took the message: its body only names
        the id, a number as its text, and gives none when it is not an object
        or the id is neither text nor a number."""
        transport = httpx2.MockTransport(lambda _: httpx2.Response(200, content=answer))
        config = HTTPProviderConfig(webhook_url="https://93.184.216.34/hook")
        provider = WebhookHTTPProvider(config, transport=transport)
        try:
            result = await provider.send(_make_event(), to="user-123")
        finally:
            await provider.close()

        assert result.success is True
        assert result.provider_message_id == message_id

    async def test_a_subclass_shapes_the_body_and_headers_send_posts(self) -> None:
        """``build_payload`` and ``build_headers`` are the extension points:
        ``send()`` posts what a subclass returns, signed as it signs."""
        seen: list[httpx2.Request] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            seen.append(request)
            return httpx2.Response(200, json={})

        class SlackLike(WebhookHTTPProvider):
            def build_payload(self, event: RoomEvent, to: str, text: str) -> dict[str, Any]:
                return {"text": text}

            def build_headers(self, body: str) -> dict[str, str]:
                return {**super().build_headers(body), "X-Signed-By": self.config.headers["Id"]}

        config = HTTPProviderConfig(webhook_url="https://93.184.216.34/hook", headers={"Id": "a1"})
        provider = SlackLike(config, transport=httpx2.MockTransport(handler))
        try:
            await provider.send(_make_event("hi"), to="user-123")
        finally:
            await provider.close()

        assert provider.config is config
        assert json.loads(seen[0].content) == {"text": "hi"}
        assert seen[0].headers["X-Signed-By"] == "a1"
        assert seen[0].headers["Content-Type"] == "application/json"

    async def test_config_defaults(self) -> None:
        config = HTTPProviderConfig(webhook_url="https://93.184.216.34/hook")
        assert config.webhook_url == "https://93.184.216.34/hook"
        assert config.secret is None
        assert config.timeout == 30.0
        assert config.headers == {}


@requires_native
class TestParseHTTPWebhook:
    def test_metadata_and_audit_are_independent_of_the_caller(self) -> None:
        number = 10**310 + 1
        metadata = {"ids": [number]}
        payload = {"sender_id": "user", "metadata": metadata, "extra": number}
        message = parse_http_webhook(payload, "web")
        metadata["ids"].clear()
        assert message.metadata == {"ids": [number]}
        message.metadata["ids"].clear()
        assert message.raw_payload == {
            "sender_id": "user",
            "metadata": {"ids": [number]},
            "extra": number,
        }

    def test_refuse_invalid_fields(self) -> None:
        with pytest.raises(KeyError, match="sender_id"):
            parse_http_webhook({}, "web")
        for wrong in ({"metadata": []}, {"body": 42}, {"external_id": []}, {"sender_id": None}):
            with pytest.raises(ValidationError):
                parse_http_webhook({"sender_id": "user", **wrong}, "web")

    def test_parse_webhook(self) -> None:
        payload = {
            "sender_id": "user-123",
            "body": "Hello!",
            "external_id": "msg-456",
            "metadata": {"source": "web"},
        }
        msg = parse_http_webhook(payload, channel_id="http1")

        assert msg.channel_id == "http1"
        assert msg.sender_id == "user-123"
        assert isinstance(msg.content, TextContent)
        assert msg.content.body == "Hello!"
        assert msg.external_id == "msg-456"
        assert msg.idempotency_key == "msg-456"
        assert msg.metadata == {"source": "web"}

    def test_parse_webhook_minimal(self) -> None:
        payload = {"sender_id": "user-123", "body": "Hi"}
        msg = parse_http_webhook(payload, channel_id="http1")

        assert msg.sender_id == "user-123"
        assert msg.content.body == "Hi"  # type: ignore[union-attr]
        assert msg.external_id is None
        assert msg.metadata == {}

    def test_parse_webhook_with_metadata(self) -> None:
        payload = {
            "sender_id": "user-999",
            "body": "Full payload",
            "external_id": "ext-1",
            "metadata": {"priority": "high", "tags": ["urgent"]},
        }
        msg = parse_http_webhook(payload, channel_id="http1")

        assert msg.metadata["priority"] == "high"
        assert msg.metadata["tags"] == ["urgent"]
        assert msg.external_id == "ext-1"


@requires_native
async def test_room_delivers_one_signed_reply_to_the_bound_recipient(endpoint: SMSWire) -> None:
    config = HTTPProviderConfig(webhook_url="https://93.184.216.34/hook", secret="test-key")
    provider = WebhookHTTPProvider(config)
    endpoint.reply({"message_id": "reply"})
    kit = RoomKit()
    kit.register_channel(HTTPChannel("web", provider=provider))
    kit.register_channel(WebSocketChannel("agent"))
    try:
        await kit.create_room(room_id="r")
        await kit.attach_channel("r", "web", metadata={"recipient_id": "alice"})
        await kit.attach_channel("r", "agent")
        inbound = parse_http_webhook(
            {"sender_id": "alice", "body": "hello", "external_id": "in"}, "web"
        )
        received = await kit.process_inbound(inbound, room_id="r")
        assert not received.blocked and not endpoint.requests
        await kit.process_inbound(
            InboundMessage(
                channel_id="agent", sender_id="bob", content=TextContent(body="received")
            ),
            room_id="r",
        )
        [request] = endpoint.requests
        body = json.loads(request.content)
        assert (body["room_id"], body["recipient_id"], body["content"]["body"]) == (
            "r",
            "alice",
            "received",
        )
        assert (
            request.headers["X-RoomKit-Signature"]
            == hmac.new(b"test-key", request.content, hashlib.sha256).hexdigest()
        )
    finally:
        await kit.close()


async def test_webhook_requires_native_package_even_with_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "roomkit_providers.http.webhook", None)
    config = HTTPProviderConfig(webhook_url="https://93.184.216.34/hook", secret="private-key")
    with pytest.raises(ImportError, match="roomkit-providers"):
        WebhookHTTPProvider(config)
    with pytest.raises(ImportError, match="roomkit-providers"):
        parse_http_webhook({"sender_id": "user"}, "web")

    with pytest.raises(ImportError, match="roomkit-providers"):
        WebhookHTTPProvider(config, transport=httpx2.MockTransport(lambda _: httpx2.Response(200)))


@requires_native
async def test_explicit_transport_receives_the_native_signed_request() -> None:
    config = HTTPProviderConfig(webhook_url="https://93.184.216.34/hook", secret="private-key")

    def answer(request: httpx2.Request) -> httpx2.Response:
        expected = hmac.new(b"private-key", request.content, hashlib.sha256).hexdigest()
        assert request.headers["X-RoomKit-Signature"] == expected
        return httpx2.Response(200, json={"message_id": "accepted"})

    provider = WebhookHTTPProvider(config, transport=httpx2.MockTransport(answer))
    try:
        result = await provider.send(_make_event(), "user")
        assert result.provider_message_id == "accepted"
    finally:
        await provider.close()
