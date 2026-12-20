"""Tests for the Twilio SMS provider."""

from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import pytest

from roomkit import RoomKit
from roomkit.channels import SMSChannel, WebSocketChannel
from roomkit.models.channel import RetryPolicy
from roomkit.models.event import CompositeContent, MediaContent, TextContent
from roomkit.providers.twilio import (
    TwilioConfig,
    TwilioSMSProvider,
    parse_twilio_webhook,
)
from tests.conftest import make_event, make_media_event
from tests.test_providers.sms_wire import SMSWire, requires_sms


def _config(**overrides: Any) -> TwilioConfig:
    defaults: dict[str, Any] = {
        "account_sid": "ACtest123",
        "auth_token": "secret123",
        "from_number": "+15145551234",
    }
    defaults.update(overrides)
    return TwilioConfig(**defaults)


def _success_response(sid: str = "SM123456") -> dict[str, Any]:
    return {
        "sid": sid,
        "status": "queued",
        "date_created": "2026-01-28T12:00:00Z",
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestTwilioConfig:
    def test_api_url(self) -> None:
        cfg = _config()
        assert cfg.api_url == "https://api.twilio.com/2010-04-01/Accounts/ACtest123/Messages.json"


@requires_sms
class TestTwilioSMSProvider:
    @pytest.mark.asyncio
    async def test_send_sms_success(self, sms_wire: SMSWire) -> None:
        sms_wire.reply(_success_response("SM-42"))
        cfg = _config()
        provider = sms_wire.provider(TwilioSMSProvider, cfg)

        telemetry = Mock()
        provider._telemetry = telemetry
        event = make_event(body="Hello from RoomKit")
        result = await provider.send(event, to="+15145559999")

        assert result.success is True
        assert result.provider_message_id == "SM-42"
        telemetry.record_metric.assert_called_once()
        args, kwargs = telemetry.record_metric.call_args
        assert args[0] == "roomkit.delivery.send_ms" and args[1] >= 0
        assert kwargs == {"unit": "ms", "attributes": {"provider": provider.name}}

        req = sms_wire.requests[0]
        assert "Messages.json" in str(req.url)
        # Check basic auth is used
        assert req.headers.get("authorization") is not None

    @pytest.mark.asyncio
    async def test_send_sms_with_messaging_service(self, sms_wire: SMSWire) -> None:
        sms_wire.reply(_success_response())
        cfg = _config(messaging_service_sid="MG123")
        provider = sms_wire.provider(TwilioSMSProvider, cfg)

        event = make_event(body="Hi")
        await provider.send(event, to="+15145559999")

        req = sms_wire.requests[0]
        body = req.read().decode()
        assert "MessagingServiceSid=MG123" in body
        # Should NOT have From when using MessagingServiceSid
        assert "From=" not in body

    @pytest.mark.asyncio
    async def test_send_sms_auth_error(self, sms_wire: SMSWire) -> None:
        sms_wire.reply({"message": "Unauthorized"}, status_code=401)
        cfg = _config()
        provider = sms_wire.provider(TwilioSMSProvider, cfg)

        event = make_event(body="test")
        result = await provider.send(event, to="+15145559999")

        assert result.success is False
        assert result.error == "auth_error"

    @pytest.mark.asyncio
    async def test_send_sms_rate_limit(self, sms_wire: SMSWire) -> None:
        sms_wire.reply({"message": "Rate limit"}, status_code=429)
        cfg = _config()
        provider = sms_wire.provider(TwilioSMSProvider, cfg)

        event = make_event(body="test")
        result = await provider.send(event, to="+15145559999")

        assert result.success is False
        assert result.error == "rate_limit"

    @pytest.mark.asyncio
    async def test_send_sms_invalid_number(self, sms_wire: SMSWire) -> None:
        sms_wire.reply(
            {"code": 21211, "message": "Invalid phone number"},
            status_code=400,
        )
        cfg = _config()
        provider = sms_wire.provider(TwilioSMSProvider, cfg)

        event = make_event(body="test")
        result = await provider.send(event, to="invalid")

        assert result.success is False
        assert result.error == "twilio_21211"

    @pytest.mark.asyncio
    async def test_from_number_override(self, sms_wire: SMSWire) -> None:
        sms_wire.reply(_success_response())
        cfg = _config()
        provider = sms_wire.provider(TwilioSMSProvider, cfg)

        event = make_event(body="Hi")
        await provider.send(event, to="+15145559999", from_="+15140001111")

        req = sms_wire.requests[0]
        body = req.read().decode()
        # URL-encoded: + becomes %2B
        assert "From=%2B15140001111" in body or "From=+15140001111" in body

    @pytest.mark.asyncio
    async def test_send_mms_with_media(self, sms_wire: SMSWire) -> None:
        sms_wire.reply(_success_response("SM-MMS"))
        cfg = _config()
        provider = sms_wire.provider(TwilioSMSProvider, cfg)

        event = make_media_event(
            url="https://example.com/image.jpg",
            mime_type="image/jpeg",
            caption="Check this!",
        )
        result = await provider.send(event, to="+15145559999")

        assert result.success is True
        req = sms_wire.requests[0]
        body = req.read().decode()
        assert "MediaUrl0=" in body
        assert "Body=" in body

    @pytest.mark.asyncio
    async def test_send_mms_media_only(self, sms_wire: SMSWire) -> None:
        sms_wire.reply(_success_response("SM-MMS2"))
        cfg = _config()
        provider = sms_wire.provider(TwilioSMSProvider, cfg)

        event = make_media_event(
            url="https://example.com/image.jpg",
            mime_type="image/jpeg",
        )
        result = await provider.send(event, to="+15145559999")

        assert result.success is True
        req = sms_wire.requests[0]
        body = req.read().decode()
        assert "MediaUrl0=" in body
        # No Body param when no caption
        assert "Body=" not in body


@requires_sms
class TestTwilioThroughTheKit:
    @pytest.mark.parametrize(
        ("status", "requests", "retryable"),
        [(400, 1, False), (403, 1, False), (429, 3, True), (503, 3, True)],
    )
    async def test_a_retry_policy_replays_only_a_failure_a_retry_may_mend(
        self, sms_wire: SMSWire, status: int, requests: int, retryable: bool
    ) -> None:
        """A refusal of the message itself is sent once and recorded final; a
        rate limit or a server error is retried, and recorded retryable when
        the retries are spent (RMK-2404)."""
        sms_wire.reply({"code": 21211, "message": "no"}, status_code=status)
        provider = sms_wire.provider(TwilioSMSProvider, _config())
        sms = SMSChannel("sms", provider=provider)
        kit = RoomKit()
        kit.register_channel(WebSocketChannel("app"))
        kit.register_channel(sms)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "app")
        await kit.attach_channel(
            "r1",
            "sms",
            metadata={sms.recipient_key: "+15145559999"},
            retry_policy=RetryPolicy(max_retries=2, base_delay_seconds=0.001),
        )

        sent = await kit.send_event("r1", "app", TextContent(body="hi"), participant_id="u1")
        stored = await kit.store.get_event(sent.id)
        await kit.close()

        assert len(sms_wire.requests) == requests
        assert stored is not None
        failed = stored.delivery_results["sms"]
        assert failed["status"] == "failed"
        assert failed["error"]["retryable"] is retryable


@requires_sms
class TestTwilioSignatureVerification:
    @pytest.mark.parametrize("rcs", [False, True])
    async def test_verify_valid_signature(self, rcs: bool) -> None:
        from roomkit.providers.twilio import TwilioRCSConfig, TwilioRCSProvider

        if rcs:
            provider = TwilioRCSProvider(
                TwilioRCSConfig(account_sid="AC1", auth_token="12345", messaging_service_sid="MG1")
            )
        else:
            provider = TwilioSMSProvider(_config(auth_token="12345"))

        # Pre-computed signature for this URL + params + auth_token
        url = "https://example.com/webhook"
        payload = b"Body=Hello&From=%2B15551234567&To=%2B15559876543"

        # Compute expected signature manually for test
        import base64
        import hashlib
        import hmac

        params = {"Body": "Hello", "From": "+15551234567", "To": "+15559876543"}
        validation_string = url
        for key in sorted(params.keys()):
            validation_string += key + params[key]
        expected_sig = base64.b64encode(
            hmac.new(b"12345", validation_string.encode(), hashlib.sha1).digest()
        ).decode()

        try:
            assert provider.verify_signature(payload, expected_sig, url=url) is True
            assert provider.verify_signature(payload + b"x", expected_sig, url=url) is False
        finally:
            await provider.close()

    def test_verify_invalid_signature(self) -> None:
        cfg = _config()
        provider = TwilioSMSProvider(cfg)

        payload = b"Body=Hello&From=%2B15551234567"
        assert provider.verify_signature(payload, "invalid", url="https://example.com") is False

    def test_verify_no_url(self) -> None:
        cfg = _config()
        provider = TwilioSMSProvider(cfg)

        assert provider.verify_signature(b"payload", "signature") is False


@requires_sms
class TestParseTwilioWebhook:
    def test_parse_webhook_inbound(self) -> None:
        payload = {
            "MessageSid": "SM123456",
            "From": "+15145551111",
            "To": "+15145552222",
            "Body": "Hello from user",
            "AccountSid": "AC123",
            "NumMedia": "0",
            "FromCity": "Montreal",
            "FromState": "QC",
            "FromCountry": "CA",
        }
        msg = parse_twilio_webhook(payload, channel_id="sms-main")

        assert msg.channel_id == "sms-main"
        assert msg.sender_id == "+15145551111"
        assert isinstance(msg.content, TextContent)
        assert msg.content.body == "Hello from user"
        assert msg.external_id == "SM123456"
        assert msg.idempotency_key == "SM123456"
        assert msg.metadata["to"] == "+15145552222"
        assert msg.metadata["account_sid"] == "AC123"
        assert msg.metadata["from_city"] == "Montreal"

    def test_parse_webhook_minimal(self) -> None:
        payload = {
            "From": "+15145551111",
            "Body": "Hi",
        }
        msg = parse_twilio_webhook(payload, channel_id="sms-main")

        assert msg.sender_id == "+15145551111"
        assert msg.content.body == "Hi"
        assert msg.external_id is None

    def test_parse_webhook_with_media(self) -> None:
        payload = {
            "MessageSid": "SM-MMS-1",
            "From": "+15145551111",
            "To": "+15145552222",
            "Body": "Look at this",
            "NumMedia": "1",
            "MediaUrl0": "https://api.twilio.com/media/img.jpg",
            "MediaContentType0": "image/jpeg",
        }
        msg = parse_twilio_webhook(payload, channel_id="sms-main")

        assert isinstance(msg.content, MediaContent)
        assert msg.content.url == "https://api.twilio.com/media/img.jpg"
        assert msg.content.caption == "Look at this"

    def test_parse_webhook_multiple_media(self) -> None:
        payload = {
            "MessageSid": "SM-MMS-2",
            "From": "+15145551111",
            "To": "+15145552222",
            "Body": "Photos",
            "NumMedia": "2",
            "MediaUrl0": "https://api.twilio.com/media/a.jpg",
            "MediaContentType0": "image/jpeg",
            "MediaUrl1": "https://api.twilio.com/media/b.png",
            "MediaContentType1": "image/png",
        }
        msg = parse_twilio_webhook(payload, channel_id="sms-main")

        assert isinstance(msg.content, CompositeContent)
        assert len(msg.content.parts) == 3  # text + 2 media

    def test_parse_webhook_media_only(self) -> None:
        payload = {
            "MessageSid": "SM-MMS-3",
            "From": "+15145551111",
            "To": "+15145552222",
            "Body": "",
            "NumMedia": "1",
            "MediaUrl0": "https://api.twilio.com/media/img.jpg",
            "MediaContentType0": "image/jpeg",
        }
        msg = parse_twilio_webhook(payload, channel_id="sms-main")

        assert isinstance(msg.content, MediaContent)
        assert msg.content.url == "https://api.twilio.com/media/img.jpg"
        assert msg.content.caption is None
