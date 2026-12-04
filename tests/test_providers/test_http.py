"""Tests for the generic HTTP webhook provider."""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any
from unittest.mock import AsyncMock

import httpx
import httpx2
import pytest

from roomkit.models.enums import ChannelType
from roomkit.models.event import EventSource, RoomEvent, TextContent
from roomkit.providers.http.config import HTTPProviderConfig
from roomkit.providers.http.provider import WebhookHTTPProvider
from roomkit.providers.http.webhook import parse_http_webhook


def _make_event(body: str = "hello") -> RoomEvent:
    return RoomEvent(
        room_id="r1",
        source=EventSource(channel_id="ch1", channel_type=ChannelType.WEBHOOK),
        content=TextContent(body=body),
    )


class TestWebhookHTTPProvider:
    async def test_send_success(self) -> None:
        config = HTTPProviderConfig(webhook_url="https://example.com/hook")
        provider = WebhookHTTPProvider(config)

        mock_response = httpx2.Response(
            200,
            json={"success": True, "message_id": "msg-001"},
            request=httpx2.Request("POST", "https://example.com/hook"),
        )
        provider._client = AsyncMock()
        provider._client.post = AsyncMock(return_value=mock_response)

        result = await provider.send(_make_event(), to="user-123")

        assert result.success is True
        assert result.provider_message_id == "msg-001"

        call_kwargs = provider._client.post.call_args
        body = json.loads(call_kwargs.kwargs["content"])
        assert body["recipient_id"] == "user-123"
        assert body["channel_id"] == "ch1"
        assert body["room_id"] == "r1"
        assert body["content"]["type"] == "text"
        assert body["content"]["body"] == "hello"

    async def test_send_goes_through_the_transport_handed_in(self) -> None:
        """The caller's transport carries the POST: the seam for an outbound policy."""
        seen: list[httpx2.Request] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            seen.append(request)
            return httpx2.Response(200, json={"message_id": "msg-002"})

        config = HTTPProviderConfig(webhook_url="https://example.com/hook")
        provider = WebhookHTTPProvider(config, transport=httpx2.MockTransport(handler))
        try:
            result = await provider.send(_make_event(), to="user-123")
        finally:
            await provider.close()

        assert result.success is True
        assert result.provider_message_id == "msg-002"
        assert [str(request.url) for request in seen] == ["https://example.com/hook"]
        assert json.loads(seen[0].content)["content"]["body"] == "hello"

    def test_an_httpx_transport_is_refused_naming_the_provider(self) -> None:
        """The client is an httpx2 one: an httpx transport would let the POST
        out, then fail on the answer with a bare ``AssertionError``."""
        never = httpx.MockTransport(lambda _: pytest.fail("a refused transport sends nothing"))
        config = HTTPProviderConfig(webhook_url="https://example.com/hook")

        with pytest.raises(TypeError, match="WebhookHTTPProvider runs on httpx2"):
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
        config = HTTPProviderConfig(webhook_url="https://example.com/hook")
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

        config = HTTPProviderConfig(webhook_url="https://example.com/hook", headers={"Id": "a1"})
        provider = SlackLike(config, transport=httpx2.MockTransport(handler))
        try:
            await provider.send(_make_event("hi"), to="user-123")
        finally:
            await provider.close()

        assert provider.config is config
        assert json.loads(seen[0].content) == {"text": "hi"}
        assert seen[0].headers["X-Signed-By"] == "a1"
        assert seen[0].headers["Content-Type"] == "application/json"

    async def test_send_with_headers(self) -> None:
        config = HTTPProviderConfig(
            webhook_url="https://example.com/hook",
            headers={"Authorization": "Bearer tok123"},
        )
        provider = WebhookHTTPProvider(config)

        mock_response = httpx2.Response(
            200,
            json={"success": True},
            request=httpx2.Request("POST", "https://example.com/hook"),
        )
        provider._client = AsyncMock()
        provider._client.post = AsyncMock(return_value=mock_response)

        await provider.send(_make_event(), to="user-123")

        call_kwargs = provider._client.post.call_args
        headers = call_kwargs.kwargs["headers"]
        assert headers["Authorization"] == "Bearer tok123"
        assert headers["Content-Type"] == "application/json"

    async def test_send_with_hmac_signature(self) -> None:
        secret = "my-secret-key"
        config = HTTPProviderConfig(
            webhook_url="https://example.com/hook",
            secret=secret,
        )
        provider = WebhookHTTPProvider(config)

        mock_response = httpx2.Response(
            200,
            json={"success": True},
            request=httpx2.Request("POST", "https://example.com/hook"),
        )
        provider._client = AsyncMock()
        provider._client.post = AsyncMock(return_value=mock_response)

        await provider.send(_make_event(), to="user-123")

        call_kwargs = provider._client.post.call_args
        headers = call_kwargs.kwargs["headers"]
        body = call_kwargs.kwargs["content"]

        expected_sig = hmac.new(secret.encode(), body.encode(), hashlib.sha256).hexdigest()
        assert headers["X-RoomKit-Signature"] == expected_sig

    async def test_send_empty_message(self) -> None:
        config = HTTPProviderConfig(webhook_url="https://example.com/hook")
        provider = WebhookHTTPProvider(config)

        event = RoomEvent(
            room_id="r1",
            source=EventSource(channel_id="ch1", channel_type=ChannelType.WEBHOOK),
            content=TextContent(body=""),
        )
        result = await provider.send(event, to="user-123")

        assert result.success is False
        assert result.error == "empty_message"

    async def test_send_timeout(self) -> None:
        config = HTTPProviderConfig(webhook_url="https://example.com/hook")
        provider = WebhookHTTPProvider(config)

        provider._client = AsyncMock()
        provider._client.post = AsyncMock(side_effect=httpx2.TimeoutException("timeout"))

        result = await provider.send(_make_event(), to="user-123")

        assert result.success is False
        assert result.error == "timeout"

    async def test_send_http_error(self) -> None:
        config = HTTPProviderConfig(webhook_url="https://example.com/hook")
        provider = WebhookHTTPProvider(config)

        mock_response = httpx2.Response(
            500,
            request=httpx2.Request("POST", "https://example.com/hook"),
        )
        provider._client = AsyncMock()
        provider._client.post = AsyncMock(
            side_effect=httpx2.HTTPStatusError(
                "Server Error", request=mock_response.request, response=mock_response
            )
        )

        result = await provider.send(_make_event(), to="user-123")

        assert result.success is False
        assert result.error == "http_500"

    async def test_config_defaults(self) -> None:
        config = HTTPProviderConfig(webhook_url="https://example.com/hook")
        assert config.webhook_url == "https://example.com/hook"
        assert config.secret is None
        assert config.timeout == 30.0
        assert config.headers == {}


class TestParseHTTPWebhook:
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
