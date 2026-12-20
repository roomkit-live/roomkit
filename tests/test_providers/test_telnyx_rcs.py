"""Tests for Telnyx RCS provider."""

from __future__ import annotations

import json
from typing import Any

import pytest

from roomkit.models.event import MediaContent, TextContent
from roomkit.providers.telnyx import (
    TelnyxRCSConfig,
    TelnyxRCSProvider,
    parse_telnyx_rcs_webhook,
)
from tests.conftest import make_event
from tests.test_providers.sms_wire import SMSWire, requires_sms


@requires_sms
class TestTelnyxRCSProvider:
    """Tests for TelnyxRCSProvider."""

    @pytest.fixture
    def config(self) -> TelnyxRCSConfig:
        return TelnyxRCSConfig(
            api_key="test-api-key",
            agent_id="test-agent-id",
            messaging_profile_id="test-profile-id",
        )

    @pytest.fixture
    def provider(self, config: TelnyxRCSConfig, sms_wire: SMSWire) -> TelnyxRCSProvider:
        return sms_wire.provider(TelnyxRCSProvider, config)

    def test_sender_id(self, provider: TelnyxRCSProvider) -> None:
        assert provider.sender_id == "test-agent-id"
        assert provider.supports_fallback

    @pytest.mark.parametrize("fallback", [True, False])
    async def test_send_text_success(
        self, provider: TelnyxRCSProvider, sms_wire: SMSWire, fallback: bool
    ) -> None:
        sms_wire.reply({"data": {"id": "msg-123", "type": "RCS"}})
        result = await provider.send(
            make_event(body="Hello via RCS"), to="+15145551234", fallback=fallback
        )
        [request] = sms_wire.requests
        assert request.method == "POST"
        assert str(request.url) == f"{sms_wire.url}/v2/messages"
        assert json.loads(request.content) == {
            "from": "test-agent-id",
            "to": "+15145551234",
            "type": "RCS",
            "text": "Hello via RCS",
            "messaging_profile_id": "test-profile-id",
        }
        assert result.success is True
        assert result.provider_message_id == "msg-123"
        assert result.channel_used == "rcs"
        assert result.fallback is False

    async def test_send_with_media(self, provider: TelnyxRCSProvider, sms_wire: SMSWire) -> None:
        sms_wire.reply({"data": {"id": "msg"}})
        from roomkit.models.event import CompositeContent, EventSource, RoomEvent

        event = RoomEvent(
            room_id="r1",
            source=EventSource(channel_id="rcs", channel_type="rcs"),
            content=CompositeContent(
                parts=[
                    TextContent(body="Check this out"),
                    MediaContent(url="https://example.com/image.jpg", mime_type="image/jpeg"),
                ]
            ),
        )
        result = await provider.send(event, to="+15145551234")

        assert result.success is True

        assert json.loads(sms_wire.requests[0].content)["media_urls"] == [
            "https://example.com/image.jpg"
        ]

    async def test_send_fallback_occurred(
        self, provider: TelnyxRCSProvider, sms_wire: SMSWire
    ) -> None:
        sms_wire.reply({"data": {"id": "msg", "type": "SMS"}})
        result = await provider.send(make_event(body="Hello"), to="+15145551234")
        assert result.success is True
        assert result.channel_used == "sms"
        assert result.fallback is True

    @pytest.mark.parametrize(
        ("status", "body", "error", "metadata"),
        [
            (401, {"error": "Unauthorized"}, "auth_error", {"retryable": False}),
            (
                400,
                {"errors": [{"code": "10015", "detail": "Bad"}]},
                "telnyx_10015",
                {"message": "Bad", "retryable": False},
            ),
            (404, {}, "http_404", {"retryable": False}),
            (429, {}, "rate_limit", {"retryable": True}),
            (503, {}, "http_503", {"retryable": True}),
        ],
    )
    async def test_send_refused(
        self,
        provider: TelnyxRCSProvider,
        sms_wire: SMSWire,
        status: int,
        body: dict[str, Any],
        error: str,
        metadata: dict[str, Any],
    ) -> None:
        """A refusal is declared retryable by its status: a rate limit or a
        server error may pass on a retry, any other refusal is final
        (RMK-2404)."""
        sms_wire.reply(body, status)
        result = await provider.send(make_event(body="Hello"), to="+15145551234")
        assert result.success is False
        assert result.error == error
        assert result.metadata == metadata

    @pytest.mark.parametrize(
        ("enabled", "status", "expected"),
        [(True, 200, True), (False, 200, False), (True, 403, False)],
    )
    async def test_check_capability(
        self,
        provider: TelnyxRCSProvider,
        sms_wire: SMSWire,
        enabled: bool,
        status: int,
        expected: bool,
    ) -> None:
        sms_wire.reply({"data": {"rcs_enabled": enabled}}, status)
        assert await provider.check_capability("+15145551234") is expected
        [request] = sms_wire.requests
        assert request.method == "GET"
        assert request.url.path == "/v2/messaging/rcs/capabilities/test-agent-id/+15145551234"


@requires_sms
class TestParseTelnyxRCSWebhook:
    """Tests for parse_telnyx_rcs_webhook."""

    def test_parse_text_message(self) -> None:
        """Parse a simple text message."""
        payload = {
            "data": {
                "event_type": "message.received",
                "payload": {
                    "id": "msg-abc123",
                    "direction": "inbound",
                    "text": "Hello from user",
                    "type": "RCS",
                    "from": {
                        "phone_number": "+15145551111",
                    },
                    "to": {
                        "agent_id": "my-agent",
                        "agent_name": "My Business",
                    },
                    "received_at": "2025-01-28T10:30:00Z",
                },
            }
        }

        message = parse_telnyx_rcs_webhook(payload, channel_id="rcs-channel")

        assert message.channel_id == "rcs-channel"
        assert message.sender_id == "+15145551111"
        assert message.external_id == "msg-abc123"
        assert isinstance(message.content, TextContent)
        assert message.content.body == "Hello from user"
        assert message.metadata["agent_id"] == "my-agent"
        assert message.metadata["type"] == "RCS"

    def test_parse_message_with_media(self) -> None:
        """Parse a message with media attachment."""
        payload = {
            "data": {
                "event_type": "message.received",
                "payload": {
                    "id": "msg-media123",
                    "direction": "inbound",
                    "text": "Check this image",
                    "type": "RCS",
                    "from": {"phone_number": "+15145551111"},
                    "to": {"agent_id": "my-agent"},
                    "media": [
                        {
                            "url": "https://example.com/image.jpg",
                            "content_type": "image/jpeg",
                        }
                    ],
                },
            }
        }

        message = parse_telnyx_rcs_webhook(payload, channel_id="rcs")

        # Single media with text becomes MediaContent with caption
        assert isinstance(message.content, MediaContent)
        assert message.content.url == "https://example.com/image.jpg"
        assert message.content.caption == "Check this image"

    def test_parse_user_file_transfer(self) -> None:
        """Parse a message with user file transfer."""
        payload = {
            "data": {
                "event_type": "message.received",
                "payload": {
                    "id": "msg-file123",
                    "direction": "inbound",
                    "text": "",
                    "type": "RCS",
                    "from": {"phone_number": "+15145551111"},
                    "to": {"agent_id": "my-agent"},
                    "user_file": {
                        "payload": {
                            "file_name": "document.pdf",
                            "file_uri": "https://example.com/files/document.pdf",
                            "mime_type": "application/pdf",
                        }
                    },
                },
            }
        }

        message = parse_telnyx_rcs_webhook(payload, channel_id="rcs")

        assert isinstance(message.content, MediaContent)
        assert message.content.url == "https://example.com/files/document.pdf"
        assert message.content.mime_type == "application/pdf"

    def test_parse_suggestion_response(self) -> None:
        """Parse a suggestion response (button click)."""
        payload = {
            "data": {
                "event_type": "message.received",
                "payload": {
                    "id": "msg-suggest123",
                    "direction": "inbound",
                    "text": "Yes, I'm interested",
                    "type": "RCS",
                    "from": {"phone_number": "+15145551111"},
                    "to": {"agent_id": "my-agent"},
                    "suggestion_response": {
                        "postback_data": "interested_yes",
                        "text": "Yes, I'm interested",
                    },
                },
            }
        }

        message = parse_telnyx_rcs_webhook(payload, channel_id="rcs")

        assert message.metadata["suggestion_response"] == {
            "postback_data": "interested_yes",
            "text": "Yes, I'm interested",
        }

    def test_parse_location_sharing(self) -> None:
        """Parse a location sharing message."""
        payload = {
            "data": {
                "event_type": "message.received",
                "payload": {
                    "id": "msg-loc123",
                    "direction": "inbound",
                    "text": "",
                    "type": "RCS",
                    "from": {"phone_number": "+15145551111"},
                    "to": {"agent_id": "my-agent"},
                    "location": {
                        "latitude": 45.5017,
                        "longitude": -73.5673,
                    },
                },
            }
        }

        message = parse_telnyx_rcs_webhook(payload, channel_id="rcs")

        assert message.metadata["location"] == {
            "latitude": 45.5017,
            "longitude": -73.5673,
        }

    def test_strict_mode_rejects_outbound(self) -> None:
        payload = {
            "data": {
                "event_type": "message.sent",
                "payload": {
                    "direction": "outbound",
                    "text": "status",
                    "id": "msg",
                    "from": {"phone_number": "+15145551111"},
                },
            }
        }
        with pytest.raises(ValueError):
            parse_telnyx_rcs_webhook(payload, "rcs")
        message = parse_telnyx_rcs_webhook(payload, "rcs", strict=False)
        assert message.raw_payload == payload
