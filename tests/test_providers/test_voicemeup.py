"""Tests for the VoiceMeUp SMS provider."""

from __future__ import annotations

import itertools
from typing import Any
from urllib.parse import parse_qs

import httpx2
import pytest

from roomkit.channels import SMSChannel, WebSocketChannel
from roomkit.core.framework import RoomKit
from roomkit.models.delivery import InboundMessage
from roomkit.models.event import MediaContent, TextContent
from roomkit.providers.voicemeup import VoiceMeUpConfig, VoiceMeUpSMSProvider
from tests.conference.test_conference_realtime import until
from tests.conftest import make_event, make_media_event
from tests.test_providers.sms_wire import SMSWire, requires_sms


def _config(**overrides: Any) -> VoiceMeUpConfig:
    defaults: dict[str, Any] = {
        "username": "testuser",
        "auth_token": "secret123",
        "from_number": "+15145551234",
    }
    defaults.update(overrides)
    return VoiceMeUpConfig(**defaults)


def _success_response(sms_hash: str = "abc123") -> dict[str, Any]:
    return {
        "response_details": {
            "response_status": "success",
            "response_messages": {
                "message": [
                    {"code": "queued_sms_hash", "_content": sms_hash},
                ]
            },
        }
    }


def _error_response(code: str, description: str = "") -> dict[str, Any]:
    return {
        "response_details": {
            "response_status": "error",
            "response_messages": {
                "message": [
                    {"code": code, "_content": description or code},
                ]
            },
        }
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _message_of(request: httpx2.Request) -> str:
    """The ``message`` field of a ``queue_sms`` request's form."""
    return parse_qs(request.content.decode(), keep_blank_values=True)["message"][0]


def _make_provider() -> VoiceMeUpSMSProvider:
    return VoiceMeUpSMSProvider(_config())


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestVoiceMeUpConfig:
    def test_production_url(self) -> None:
        cfg = _config()
        assert cfg.base_url == "https://clients.voicemeup.com/api/v1.1/json/"

    def test_sandbox_url(self) -> None:
        cfg = _config(environment="sandbox")
        assert cfg.base_url == "https://dev-clients.voicemeup.com/api/v1.1/json/"


@requires_sms
class TestVoiceMeUpSMSProvider:
    @pytest.mark.asyncio
    async def test_send_sms_success(self, sms_wire: SMSWire) -> None:
        sms_wire.reply(_success_response("hash-42"))
        cfg = _config()
        provider = sms_wire.provider(VoiceMeUpSMSProvider, cfg)

        event = make_event(body="Hello from RoomKit")
        result = await provider.send(event, to="+15145559999")

        assert result.success is True
        assert result.provider_message_id == "hash-42"

        req = sms_wire.requests[0]
        assert "queue_sms" in str(req.url)
        # Auth params in URL, message data in POST body
        body_str = req.content.decode()
        assert "source_number=15145551234" in body_str
        assert "destination_number=15145559999" in body_str

    @pytest.mark.asyncio
    async def test_send_sms_phone_formatting(self, sms_wire: SMSWire) -> None:
        sms_wire.reply(_success_response())
        cfg = _config(from_number="+15145551234")
        provider = sms_wire.provider(VoiceMeUpSMSProvider, cfg)

        event = make_event(body="Hi")
        await provider.send(event, to="+15145559999")

        req = sms_wire.requests[0]
        body_str = req.content.decode()
        assert "source_number=15145551234" in body_str
        assert "destination_number=15145559999" in body_str
        # No '+' in form data (stripped by _strip_plus)
        assert "%2B" not in body_str

    @pytest.mark.parametrize(
        ("body", "cuts"),
        [
            # 1000 characters are one part.
            ("w " * 500, []),
            # No break: cut at 1000 characters.
            ("A" * 2500, [1000, 2000]),
            ("ê" * 1500, [1000]),
            # After the last line break, its whitespace kept.
            ("a" * 990 + "\n\n" + "b" * 400, [992]),
            ("x" * 600 + "\n" + "y " * 300, [601]),
            ("\n".join(f"Line {n:02d}: your order ships soon." for n in range(1, 40)), [992]),
            ("a" * 499 + "\n" + "b " * 400, [500]),
            # Half counted in characters, not bytes.
            ("\u00e9" * 450 + "\n" + "b " * 300, [999]),
            ("a" * 500 + "\n" + "\u00e9" * 600, [501]),
            # A line break that leaves less than half: after the last
            # whitespace, where that leaves half.
            ("\u00e9" * 300 + "\n" + "b " * 400, [999]),
            ("Hi,\n" + "word " * 300, [999]),
            ("word " * 300, [1000]),
            ("a" * 499 + " " + "b" * 700, [500]),
            ("word " * 199 + "edge  " + "x" * 300 + "  tail", [1000]),
            ("a" * 998 + "\t" + "b" * 400, [999]),
            ("a" * 600 + "\r" + "a" * 600, [601]),
            ("a" * 600 + "\x0b" + "a" * 600, [601]),
            ("a" * 600 + "\x0c" + "a" * 600, [601]),
            (" " * 1200, [1000]),
            # Neither leaves half: cut at 1000.
            ("Hi " + "https://example.com/r?t=" + "q" * 1300, [1000]),
            ("\n" + "a" * 1500, [1000]),
            # Whitespace other than ASCII's is no break: a no-break space.
            ("a" * 600 + "\u00a0" + "a" * 600, [1000]),
        ],
        ids=[
            "at-the-limit",
            "no-break",
            "no-break-wide",
            "paragraph",
            "line",
            "lines",
            "line-at-half",
            "line-past-half-in-characters",
            "line-before-accents",
            "early-line-in-characters",
            "early-line",
            "words",
            "space-at-half",
            "spaces",
            "tab",
            "carriage-return",
            "vertical-tab",
            "form-feed",
            "blank",
            "early-space",
            "early-line-alone",
            "no-break-space",
        ],
    )
    async def test_a_long_text_is_sent_in_parts_that_join_back_to_it(
        self, sms_wire: SMSWire, body: str, cuts: list[int]
    ) -> None:
        """A text past 1000 characters is sent in parts of at most 1000 that
        join back to it, byte for byte: each cut after the last line break,
        else after the last ASCII whitespace, where that leaves the part half
        of them, else at 1000. textwrap turned line breaks into spaces and
        dropped the whitespace at the cuts, and a text of spaces alone
        raised."""
        sms_wire.reply(_success_response())
        provider = sms_wire.provider(VoiceMeUpSMSProvider, _config())

        result = await provider.send(make_event(body=body), to="+15145559999")

        assert result.success is True
        sent = [_message_of(request) for request in sms_wire.requests]
        bounds = [0, *cuts, len(body)]
        assert sent == [body[start:end] for start, end in itertools.pairwise(bounds)]

    async def test_a_text_of_lines_reaches_voicemeup_whole_through_the_kit(
        self, sms_wire: SMSWire
    ) -> None:
        """Through the kit, as an integrator sends it: a text of lines past
        1000 characters reaches VoiceMeUp in two parts that join back to it,
        its line breaks kept, and the delivery succeeds."""
        sms_wire.reply(_success_response())
        provider = sms_wire.provider(VoiceMeUpSMSProvider, _config())
        sms = SMSChannel("sms", provider=provider, from_number="+15145551234")
        kit = RoomKit()
        kit.register_channel(WebSocketChannel("app"))
        kit.register_channel(sms)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "app")
        await kit.attach_channel("r1", "sms", metadata={sms.recipient_key: "+15145559999"})
        body = "\n".join(
            f"Line {n:02d}: your order ships soon, details follow." for n in range(1, 25)
        )

        sent = await kit.send_event("r1", "app", TextContent(body=body), participant_id="u1")
        stored = await kit.store.get_event(sent.id)
        await kit.close()

        assert stored is not None
        # A delivery set that all succeeded records nothing on the event.
        assert stored.delivery_results == {}
        parts = [_message_of(request) for request in sms_wire.requests]
        assert len(parts) == 2
        assert "".join(parts) == body

    async def test_a_part_voicemeup_refuses_ends_the_send(self, sms_wire: SMSWire) -> None:
        """The first part VoiceMeUp refuses is the send's result, and the
        parts after it are not sent."""
        sms_wire.reply([_error_response("permission_refused"), _success_response()])
        provider = sms_wire.provider(VoiceMeUpSMSProvider, _config())

        result = await provider.send(make_event(body="A" * 2500), to="+15145559999")

        assert (result.success, result.error) == (False, "permission_refused")
        assert len(sms_wire.requests) == 1

    async def test_a_text_sent_in_parts_answers_with_its_first_part_s_id(
        self, sms_wire: SMSWire
    ) -> None:
        """A text sent whole in parts answers with its first part's id, and
        lists every part's, as a failure after one went out does (RMK-2404)."""
        sms_wire.reply([_success_response("h1"), _success_response("h2"), _success_response("h3")])
        provider = sms_wire.provider(VoiceMeUpSMSProvider, _config())

        result = await provider.send(make_event(body="A" * 2500), to="+15145559999")

        assert len(sms_wire.requests) == 3
        assert (result.success, result.provider_message_id) == (True, "h1")
        assert result.metadata == {"sent_message_ids": ["h1", "h2", "h3"]}

    async def test_a_segment_refused_after_others_went_out_is_final(
        self, sms_wire: SMSWire
    ) -> None:
        """A retry re-sends every segment, so once one went out the refusal
        is final and names the ones sent (RMK-2404)."""
        sms_wire.reply([_success_response("h1"), _success_response("h2"), _error_response("busy")])
        provider = sms_wire.provider(VoiceMeUpSMSProvider, _config())

        result = await provider.send(make_event(body="A" * 2500), to="+15145559999")
        await provider.close()

        assert result.success is False
        assert result.error == "busy"
        assert result.provider_message_id == "h1"
        assert result.metadata == {
            "description": "busy",
            "retryable": False,
            "sent_message_ids": ["h1", "h2"],
        }

    @pytest.mark.asyncio
    async def test_send_sms_error_duplicate(self, sms_wire: SMSWire) -> None:
        sms_wire.reply(_error_response("duplicate_entry", "SMS already queued"))
        cfg = _config()
        provider = sms_wire.provider(VoiceMeUpSMSProvider, cfg)

        event = make_event(body="dup")
        result = await provider.send(event, to="+15145559999")

        assert result.success is False
        assert result.error == "duplicate_entry"

    @pytest.mark.asyncio
    async def test_send_sms_error_permission(self, sms_wire: SMSWire) -> None:
        sms_wire.reply(_error_response("permission_refused"))
        cfg = _config()
        provider = sms_wire.provider(VoiceMeUpSMSProvider, cfg)

        event = make_event(body="nope")
        result = await provider.send(event, to="+15145559999")

        assert result.success is False
        assert result.error == "permission_refused"

    @pytest.mark.asyncio
    async def test_send_mms_with_caption(self, sms_wire: SMSWire) -> None:
        """VoiceMeUp sends MMS with attachment and message."""
        sms_wire.reply(_success_response())
        cfg = _config()
        provider = sms_wire.provider(VoiceMeUpSMSProvider, cfg)

        event = make_media_event(
            url="https://example.com/image.jpg",
            mime_type="image/jpeg",
            caption="Check this!",
        )
        result = await provider.send(event, to="+15145559999")

        assert result.success is True
        req = sms_wire.requests[0]
        body_str = req.content.decode()
        assert "message=Check" in body_str
        assert "attachment=https" in body_str  # singular, in POST body

    @pytest.mark.asyncio
    async def test_send_mms_no_caption(self, sms_wire: SMSWire) -> None:
        """VoiceMeUp sends MMS with attachment only (no message)."""
        sms_wire.reply(_success_response())
        cfg = _config()
        provider = sms_wire.provider(VoiceMeUpSMSProvider, cfg)

        event = make_media_event(
            url="https://example.com/image.jpg",
            mime_type="image/jpeg",
        )
        result = await provider.send(event, to="+15145559999")

        assert result.success is True
        req = sms_wire.requests[0]
        body_str = req.content.decode()
        assert "attachment=https" in body_str
        assert "message=" not in body_str  # No message param when no caption


@requires_sms
class TestParseInbound:
    def test_parse_inbound_sms(self) -> None:
        provider = _make_provider()
        payload = {
            "message": "Hello from user",
            "source_number": "+15145551111",
            "destination_number": "+15145552222",
            "direction": "inbound",
            "sms_hash": "hash-abc",
            "datetime_transmission": "2026-01-27T10:30:00Z",
        }
        msg = provider.parse_inbound(payload, channel_id="sms-main")

        assert msg is not None
        assert msg.channel_id == "sms-main"
        assert msg.sender_id == "+15145551111"
        assert isinstance(msg.content, TextContent)
        assert msg.content.body == "Hello from user"
        assert msg.external_id == "hash-abc"
        assert msg.idempotency_key == "hash-abc"
        assert msg.metadata["destination_number"] == "+15145552222"
        assert msg.metadata["direction"] == "inbound"
        assert msg.metadata["has_attachment"] is False

    def test_parse_inbound_with_attachment(self) -> None:
        """Real VoiceMeUp MMS payload format."""
        provider = _make_provider()
        payload = {
            "sms_log_id": "5236238",
            "sms_hash": "ce650cb8-1c2d-a751-d397-31b901ec4efd",
            "datetime": "2026-01-28 10:29:05",
            "date": "2026-01-28",
            "time": "10:29:02",
            "direction": "inbound",
            "source_number": "14188050723",
            "destination_number": "14184805945",
            "client_did_id": "87289",
            "message": "",
            "attachment": "https://clients.voicemeup.com/file/ce650cb8.mms.jpg",
            "attachment_size": "93002",
            "attachment_mime_type": "image/jpeg",
            "status": "enabled",
            "transmission_status": "completed",
            "datetime_transmission": "2026-01-28 10:29:02",
        }
        msg = provider.parse_inbound(payload, channel_id="sms-main")

        assert msg is not None
        assert isinstance(msg.content, MediaContent)
        assert msg.content.url == "https://clients.voicemeup.com/file/ce650cb8.mms.jpg"
        assert msg.content.mime_type == "image/jpeg"
        assert msg.content.caption is None  # Empty message
        assert msg.metadata["has_attachment"] is True

    def test_parse_inbound_with_attachment_and_caption(self) -> None:
        provider = _make_provider()
        payload = {
            "message": "Look at this",
            "source_number": "+15145551111",
            "destination_number": "+15145552222",
            "direction": "inbound",
            "sms_hash": "hash-mms",
            "attachment": "https://cdn.voicemeup.com/img.jpg",
            "attachment_mime_type": "image/jpeg",
        }
        msg = provider.parse_inbound(payload, channel_id="sms-main")

        assert msg is not None
        assert isinstance(msg.content, MediaContent)
        assert msg.content.url == "https://cdn.voicemeup.com/img.jpg"
        assert msg.content.caption == "Look at this"
        assert msg.metadata["has_attachment"] is True

    def test_parse_inbound_legacy_attachment_url_field(self) -> None:
        """Backwards compatibility with attachment_url field name."""
        provider = _make_provider()
        payload = {
            "message": "",
            "source_number": "+15145551111",
            "destination_number": "+15145552222",
            "sms_hash": "hash-mms2",
            "attachment_url": "https://cdn.voicemeup.com/img.jpg",
            "attachment_type": "image/jpeg",
        }
        msg = provider.parse_inbound(payload, channel_id="sms-main")

        assert msg is not None
        assert isinstance(msg.content, MediaContent)
        assert msg.content.url == "https://cdn.voicemeup.com/img.jpg"
        assert msg.content.mime_type == "image/jpeg"


@requires_sms
class TestMMSAggregation:
    """Tests for automatic MMS webhook aggregation."""

    def _make_mms_html_payload(
        self,
        text: str = "Hello",
        source: str = "14188050723",
        dest: str = "14184805945",
        timestamp: str = "2026-01-28 13:00:14",
    ) -> dict[str, Any]:
        """Create a VoiceMeUp MMS metadata webhook (first part)."""
        return {
            "sms_log_id": "5237355",
            "sms_hash": "c3efc8a3-f901-52ac-9868-93f6e89d10f6",
            "datetime": "2026-01-28 13:00:16",
            "date": "2026-01-28",
            "time": "13:00:14",
            "direction": "inbound",
            "source_number": source,
            "destination_number": dest,
            "message": text,
            "attachment": "https://clients.voicemeup.com/file/c3efc8a3.mms.html",
            "attachment_size": "343",
            "attachment_mime_type": "text/html",
            "datetime_transmission": timestamp,
        }

    def _make_mms_image_payload(
        self,
        source: str = "14188050723",
        dest: str = "14184805945",
        timestamp: str = "2026-01-28 13:00:14",
    ) -> dict[str, Any]:
        """Create a VoiceMeUp MMS image webhook (second part)."""
        return {
            "sms_log_id": "5237356",
            "sms_hash": "249fad7f-dc67-09bb-52d6-cd752856bae0",
            "datetime": "2026-01-28 13:00:17",
            "date": "2026-01-28",
            "time": "13:00:14",
            "direction": "inbound",
            "source_number": source,
            "destination_number": dest,
            "message": "",
            "attachment": "https://clients.voicemeup.com/file/249fad7f.mms.jpg",
            "attachment_size": "93002",
            "attachment_mime_type": "image/jpeg",
            "datetime_transmission": timestamp,
        }

    def _make_sms_payload(self, text: str = "Plain SMS") -> dict[str, Any]:
        """Create a regular SMS webhook (no attachment)."""
        return {
            "sms_hash": "sms-hash-123",
            "direction": "inbound",
            "source_number": "14188050723",
            "destination_number": "14184805945",
            "message": text,
            "datetime_transmission": "2026-01-28 14:00:00",
        }

    def test_regular_sms_passes_through(self) -> None:
        """Regular SMS (no attachment) should return immediately."""
        provider = _make_provider()
        payload = self._make_sms_payload("Hello world")
        result = provider.parse_inbound(payload, channel_id="sms")

        assert result is not None
        assert isinstance(result.content, TextContent)
        assert result.content.body == "Hello world"

    def test_mms_html_buffers(self) -> None:
        """First MMS webhook (.mms.html) should buffer and return None."""
        provider = _make_provider()
        payload = self._make_mms_html_payload(text="Check this image")
        result = provider.parse_inbound(payload, channel_id="sms")

        assert result is None
        matching = self._make_mms_image_payload()
        merged = provider.parse_inbound(matching, channel_id="sms")
        assert merged is not None and merged.content.caption == payload["message"]

    def test_mms_merge_text_and_image(self) -> None:
        """Second MMS webhook should merge with buffered text."""
        provider = _make_provider()
        # First webhook: text + .mms.html
        html_payload = self._make_mms_html_payload(text="Look at this photo!")
        result1 = provider.parse_inbound(html_payload, channel_id="sms")
        assert result1 is None

        # Second webhook: image (same source/dest/timestamp)
        image_payload = self._make_mms_image_payload()
        result2 = provider.parse_inbound(image_payload, channel_id="sms")

        assert result2 is not None
        assert isinstance(result2.content, MediaContent)
        assert result2.content.url == "https://clients.voicemeup.com/file/249fad7f.mms.jpg"
        assert result2.content.caption == "Look at this photo!"
        late = provider.parse_inbound(self._make_mms_image_payload(), channel_id="sms")
        assert late is not None and late.content.caption is None

    def test_mms_merge_combines_sms_hash(self) -> None:
        """Merged MMS should combine both sms_hash values."""
        provider = _make_provider()
        html_payload = self._make_mms_html_payload()
        provider.parse_inbound(html_payload, channel_id="sms")

        image_payload = self._make_mms_image_payload()
        result = provider.parse_inbound(image_payload, channel_id="sms")

        assert result is not None
        # Combined hash for traceability
        assert "c3efc8a3-f901-52ac-9868-93f6e89d10f6" in result.external_id
        assert "249fad7f-dc67-09bb-52d6-cd752856bae0" in result.external_id

    def test_mms_different_sender_no_merge(self) -> None:
        """MMS from different sender should not merge."""
        provider = _make_provider()
        # First webhook from sender A
        html_payload = self._make_mms_html_payload(source="14181111111")
        provider.parse_inbound(html_payload, channel_id="sms")

        # Second webhook from sender B (different source)
        image_payload = self._make_mms_image_payload(source="14182222222")
        result = provider.parse_inbound(image_payload, channel_id="sms")

        # Should NOT merge — image becomes standalone MMS
        assert result is not None
        assert isinstance(result.content, MediaContent)
        assert result.content.caption is None  # No text merged
        matching = self._make_mms_image_payload(source="14181111111")
        merged = provider.parse_inbound(matching, channel_id="sms")
        assert merged is not None and merged.content.caption == "Hello"

    def test_mms_different_timestamp_no_merge(self) -> None:
        """MMS with different timestamp should not merge."""
        provider = _make_provider()
        html_payload = self._make_mms_html_payload(timestamp="2026-01-28 13:00:14")
        provider.parse_inbound(html_payload, channel_id="sms")

        image_payload = self._make_mms_image_payload(timestamp="2026-01-28 13:05:00")
        result = provider.parse_inbound(image_payload, channel_id="sms")

        assert result is not None
        assert result.content.caption is None  # No merge
        matching = self._make_mms_image_payload(timestamp="2026-01-28 13:00:14")
        merged = provider.parse_inbound(matching, channel_id="sms")
        assert merged is not None and merged.content.caption == "Hello"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("callback", [False, True])
    async def test_mms_logs_omit_phone_numbers(
        self, caplog: pytest.LogCaptureFixture, callback: bool
    ) -> None:
        caplog.set_level("DEBUG", logger="roomkit.providers.voicemeup.sms")
        provider = _make_provider()
        received: list[InboundMessage] = []
        provider.configure_mms(timeout_seconds=0, on_timeout=received.append if callback else None)
        try:
            provider.parse_inbound(self._make_mms_html_payload(), "sms")
            provider.parse_inbound(self._make_mms_image_payload(), "sms")
            provider.parse_inbound(
                self._make_mms_html_payload(timestamp="2026-01-28 13:10:00"), "sms"
            )
            await until(lambda: "MMS timeout:" in caplog.text)
        finally:
            await provider.close()

        assert "merged text + media" in caplog.text
        assert bool(received) is callback
        assert ("discarding orphaned text" in caplog.text) is not callback
        for number in ("14188050723", "14184805945"):
            assert number not in caplog.text
            assert all(number not in repr(record.args) for record in caplog.records)

    async def test_timeout_emits_text_only(self) -> None:
        """If second webhook never arrives, emit text-only after timeout."""
        received: list[InboundMessage] = []

        async def on_timeout(msg: InboundMessage) -> None:
            received.append(msg)

        provider = _make_provider()
        provider.configure_mms(timeout_seconds=0.01, on_timeout=on_timeout)

        html_payload = self._make_mms_html_payload(text="Where is my image?")
        result = provider.parse_inbound(html_payload, channel_id="sms")
        assert result is None

        await until(lambda: received)  # the 10 ms wait for the second part ran out

        assert len(received) == 1
        assert isinstance(received[0].content, TextContent)
        assert received[0].content.body == "Where is my image?"
        late = provider.parse_inbound(self._make_mms_image_payload(), channel_id="sms")
        assert late is not None and late.content.caption is None

    def test_standalone_mms_image_passes_through(self) -> None:
        """MMS image without prior .mms.html should pass through."""
        provider = _make_provider()
        payload = self._make_mms_image_payload()
        result = provider.parse_inbound(payload, channel_id="sms")

        assert result is not None
        assert isinstance(result.content, MediaContent)
        assert result.content.url == "https://clients.voicemeup.com/file/249fad7f.mms.jpg"
