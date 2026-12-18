"""Chert text contracts. Every send goes through an in-process HTTP transport."""

from __future__ import annotations

import hmac
import json
import time
from typing import Any
from uuid import uuid4

import httpx2
import pytest
from pydantic import ValidationError

from roomkit import AIChannel, ChannelType, IMessageChannel, RoomKit, TextContent
from roomkit.models.event import EventSource, RoomEvent
from roomkit.providers.ai import MockAIProvider
from roomkit.providers.imessage import (
    ChertConfig,
    ChertIMessageProvider,
    ChertSharedConfig,
    ChertSharedIMessageProvider,
)


def event(body: str = "Salut") -> RoomEvent:
    return RoomEvent(
        room_id="r",
        source=EventSource(channel_id="chat", channel_type=ChannelType.IMESSAGE),
        content=TextContent(body=body),
    )


def dedicated() -> ChertIMessageProvider:
    return ChertIMessageProvider(
        ChertConfig(tenant="tenant", signing_secret="testing", webhook_secret="subscription")
    )


def incoming() -> dict[str, Any]:
    return {
        "event_type": "message.received",
        "partner_id": "tenant",
        "event_id": "event-4",
        "data": {
            "chat": {"id": "c", "is_group": False},
            "message": {
                "id": "m",
                "direction": "inbound",
                "sender_handle": {"handle": "caller@example.org", "is_me": False},
                "parts": [{"type": "text", "value": "Salut"}, {"type": "media"}],
            },
        },
    }


def signed(raw: bytes, offset: int = 0) -> str:
    stamp = str(int(time.time()) + offset)
    mac = hmac.digest(b"subscription", stamp.encode() + b"." + raw, "sha256").hex()
    return f"t={stamp},v1={mac}"


async def test_signature_and_inbound_identity() -> None:
    provider = dedicated()
    raw = json.dumps(incoming()).encode()
    try:
        message = provider.webhook(raw, signed(raw), channel_id="chat")
        assert message and message.sender_id == "caller@example.org"
        assert message.metadata == {"chat_id": "c"}
        assert message.idempotency_key == "event-4"
        assert message.provider_message_id == message.external_id == "m"
        assert message.content == TextContent(body="Salut")
        assert message.raw_payload == incoming()
        for bad in ("", signed(raw, -310), signed(raw, 310), signed(raw + b" ")):
            with pytest.raises(ValueError, match="signature"):
                provider.webhook(raw, bad, channel_id="chat")
        for key, value in (
            ("partner_id", "other"),
            ("event_type", "message.sent"),
            ("data", None),
        ):
            raw = json.dumps({**incoming(), key: value}).encode()
            assert provider.webhook(raw, signed(raw), channel_id="chat") is None
        for key, value in (
            ("direction", "outbound"),
            ("parts", []),
            ("sender_handle", {"is_me": True}),
        ):
            payload = incoming()
            payload["data"]["message"][key] = value
            raw = json.dumps(payload).encode()
            assert provider.webhook(raw, signed(raw), channel_id="chat") is None
        group = incoming()
        group["data"]["chat"]["is_group"] = True
        raw = json.dumps(group).encode()
        assert provider.webhook(raw, signed(raw), channel_id="chat") is None
    finally:
        await provider.close()


async def test_dedicated_routes_and_stable_send_keys() -> None:
    calls = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.url.host == "console.chert.dev"
        assert request.headers["x-chert-tenant"] == "tenant"
        assert request.headers["authorization"] == "Bearer testing"
        calls.append(request)
        if request.url.path == "/api/v1/send":
            return httpx2.Response(
                202, json={"message_id": "out", "status": "queued", "chat_id": "c"}
            )
        if request.method == "GET":
            assert request.url.path == "/api/v1/messages/out"
            return httpx2.Response(200, json={"message": {"id": "out", "status": "sent"}})
        assert request.url.path == "/api/v1/chats/c/messages"
        return httpx2.Response(
            200, json={"message": {"id": "reply", "status": "sent", "service": "sms"}}
        )

    provider = dedicated()
    await provider.close()
    provider._client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    try:
        msg = event()
        assert not (await provider.send(msg, "..")).success
        assert not (await provider.send(event(" "), "c")).success
        assert not calls
        queued = await provider.send_to_handle(msg, "caller@example.org")
        assert queued.success and queued.metadata["status"] == "queued"
        assert (await provider.message_status("out")).metadata["status"] == "sent"
        first = await provider.send(msg, queued.metadata["chat_id"])
        assert first.success and first.metadata["service"] == "sms"
        assert first.provider_message_id == "reply"
        await provider.send(msg, "c")
        assert calls[-1].content == calls[-2].content
        assert json.loads(calls[-1].content)["message"]["parts"] == [
            {"type": "text", "value": "Salut"}
        ]
    finally:
        await provider.close()


async def test_sse_reconnect() -> None:
    calls = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/v1/events/stream"
        calls.append(request)
        if len(calls) == 1:
            return httpx2.Response(
                200,
                text=": heartbeat\n\nevent: close\n"
                'data: {"reason":"ttl_reached","reconnect_with_since":"cursor"}\n\n',
            )
        assert request.url.params["since"] == "cursor"
        return httpx2.Response(200, text="data: " + json.dumps({"payload": incoming()}) + "\n\n")

    provider = dedicated()
    await provider.close()
    provider._client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    stream = provider.events(channel_id="chat")
    try:
        assert (await anext(stream)).idempotency_key == "event-4"
        with pytest.raises(ConnectionError):
            await anext(stream)
    finally:
        await stream.aclose()
        await provider.close()


def test_credentials_and_ambiguous_contacts() -> None:
    with pytest.raises(ValidationError):
        ChertConfig(tenant="tenant", signing_secret="ftk_example")
    with pytest.raises(ValidationError):
        ChertSharedConfig(
            project_id=uuid4(), line_id=uuid4(), api_key="other", contacts={"a": "+12025550100"}
        )
    with pytest.raises(ValidationError):
        ChertSharedConfig(
            project_id=uuid4(),
            line_id=uuid4(),
            api_key="ftk_example",
            contacts={"a": "+12025550100", "b": "+12125550100"},
        )


async def test_shared_roomkit_reply_once() -> None:
    line, project = uuid4(), uuid4()
    config = ChertSharedConfig(
        project_id=project, line_id=line, api_key="ftk_example", contacts={"guest": "+12025550100"}
    )
    assert "ftk_example" not in repr(config) and "0100" not in repr(config)
    provider = ChertSharedIMessageProvider(config)
    await provider.close()
    sent = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert str(request.url) == "https://app.chert.dev/api/v1/shared-messages"
        assert request.headers["X-Chert-Project-Id"] == str(project)
        assert request.headers["Authorization"] == "Bearer ftk_example"
        if request.method == "GET":
            item = {
                "id": "m",
                "line_id": str(line),
                "text": "Salut",
                "masked_recipient": "•••0100",
                "direction": "inbound",
            }
            return httpx2.Response(
                200,
                json={
                    "data": {
                        "items": [
                            {**item, "direction": "outbound"},
                            {**item, "line_id": "other"},
                            {**item, "masked_recipient": "•••0000"},
                            item,
                        ]
                    }
                },
            )
        sent.append(request)
        return httpx2.Response(202, json={"data": {"id": "reply", "state": "pending"}})

    provider._client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    kit = RoomKit()
    ai = MockAIProvider(responses=["Bonjour !"])
    kit.register_channel(IMessageChannel("line", provider=provider))
    kit.register_channel(AIChannel("ai", provider=ai))
    try:
        assert not (await provider.send(event(), "unknown")).success
        assert not (await provider.send(event("a" * 4001), "guest")).success
        room = await kit.create_room()
        await kit.attach_channel(room.id, "line", metadata={"imessage_chat_id": "guest"})
        await kit.attach_channel(room.id, "ai")
        for duplicate in [False, True]:
            (message,) = await provider.inbox(channel_id="line")
            assert message.sender_id == message.metadata["chat_id"] == "guest"
            result = await kit.process_inbound(message, room_id=room.id)
            assert result.duplicate is duplicate
        assert len(sent) == len(ai.calls) == 1
        assert json.loads(sent[0].content) == {
            "line_id": str(line),
            "text": "Bonjour !",
            "recipient": "+12025550100",
        }
        assert 8 <= len(sent[0].headers["Idempotency-Key"]) <= 200
    finally:
        await kit.close()


@pytest.mark.parametrize("status", [200, 400, 429, 503])
async def test_no_blind_retry(status: int) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status, json={"data": {"id": "out", "state": "unknown"}})

    provider = dedicated()
    await provider.close()
    provider._client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    try:
        result = await provider.send(event(), "c")
        assert not result.success and result.metadata["retryable"] is False
    finally:
        await provider.close()
