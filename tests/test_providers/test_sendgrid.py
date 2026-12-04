"""Tests for the SendGrid provider."""

from __future__ import annotations

import base64
import json
from typing import Any

import httpx2
import pytest

from roomkit import RoomKit
from roomkit.channels import EmailChannel, WebSocketChannel
from roomkit.models.event import (
    CompositeContent,
    EventContent,
    EventSource,
    MediaContent,
    RichContent,
    RoomEvent,
    TemplateContent,
    TextContent,
    ToolCallContent,
)
from roomkit.providers.sendgrid import SendGridConfig, SendGridProvider
from tests.conftest import make_event

_PICTURE = "https://cdn.example.com/a.png?w=1&h=2"
_REPORT = "https://cdn.example.com/report.pdf"
_PNG_BYTES = b"\x89PNG\r\n\x1a\n"
_PNG = base64.b64encode(_PNG_BYTES).decode()
_PDF = base64.b64encode(b"%PDF-1.7").decode()


def _config(**overrides: Any) -> SendGridConfig:
    defaults: dict[str, Any] = {
        "api_key": "sg-secret-key",
        "from_email": "noreply@example.com",
    }
    defaults.update(overrides)
    return SendGridConfig(**defaults)


class _MockTransport(httpx2.AsyncBaseTransport):
    """Returns a 202 Accepted with X-Message-Id header (SendGrid success)."""

    def __init__(self, message_id: str = "msg-123", status_code: int = 202) -> None:
        self._message_id = message_id
        self._status_code = status_code
        self.requests: list[httpx2.Request] = []

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return httpx2.Response(
            self._status_code,
            headers={"X-Message-Id": self._message_id},
            request=request,
        )


class _ErrorTransport(httpx2.AsyncBaseTransport):
    """Returns a JSON error response."""

    def __init__(self, status_code: int = 400, error_message: object = "Bad request") -> None:
        self._status_code = status_code
        self._error_message = error_message

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        body = {"errors": [{"message": self._error_message}]}
        resp = httpx2.Response(
            self._status_code,
            json=body,
            request=request,
        )
        resp.raise_for_status()
        return resp  # pragma: no cover


class _RateLimitTransport(httpx2.AsyncBaseTransport):
    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(429, request=request)


class TestSendGridConfig:
    def test_defaults(self) -> None:
        cfg = _config()
        assert cfg.from_email == "noreply@example.com"
        assert cfg.base_url == "https://api.sendgrid.com/v3/mail/send"
        assert cfg.timeout == 30.0
        assert cfg.from_name is None


class TestSendGridProvider:
    @pytest.mark.asyncio
    async def test_send_success(self) -> None:
        transport = _MockTransport("msg-42")
        provider = SendGridProvider(_config())
        provider._client = httpx2.AsyncClient(transport=transport)

        event = make_event(body="Hello!")
        result = await provider.send(event, to="user@example.com", subject="Hi")

        assert result.success is True
        assert result.provider_message_id == "msg-42"

        # Verify JSON payload structure
        body = json.loads(transport.requests[0].content.decode())
        assert body["personalizations"] == [{"to": [{"email": "user@example.com"}]}]
        assert body["from"] == {"email": "noreply@example.com"}
        assert body["subject"] == "Hi"
        assert body["content"] == [{"type": "text/plain", "value": "Hello!"}]

    @pytest.mark.asyncio
    async def test_send_bearer_auth(self) -> None:
        transport = _MockTransport()
        provider = SendGridProvider(_config())
        provider._client = httpx2.AsyncClient(transport=transport)

        event = make_event(body="Hi")
        await provider.send(event, to="user@example.com")

        auth_header = transport.requests[0].headers["authorization"]
        assert auth_header == "Bearer sg-secret-key"

    @pytest.mark.asyncio
    async def test_send_passes_from_name(self) -> None:
        transport = _MockTransport()
        provider = SendGridProvider(_config(from_name="RoomKit"))
        provider._client = httpx2.AsyncClient(transport=transport)

        event = make_event(body="Hi")
        await provider.send(event, to="user@example.com")

        body = json.loads(transport.requests[0].content.decode())
        assert body["from"] == {"email": "noreply@example.com", "name": "RoomKit"}

    @pytest.mark.asyncio
    async def test_send_overrides_from_address(self) -> None:
        transport = _MockTransport()
        provider = SendGridProvider(_config())
        provider._client = httpx2.AsyncClient(transport=transport)

        event = make_event(body="Hi")
        await provider.send(event, to="a@b.com", from_="custom@example.com")

        body = json.loads(transport.requests[0].content.decode())
        assert body["from"]["email"] == "custom@example.com"

    @pytest.mark.asyncio
    async def test_send_rich_content_as_html(self) -> None:
        """A rich text that gives no plain text is sent as HTML alone: none
        is derived from its HTML (RMK-2415)."""
        transport = _MockTransport()
        provider = SendGridProvider(_config())
        provider._client = httpx2.AsyncClient(transport=transport)

        event = RoomEvent(
            room_id="r1",
            source=EventSource(channel_id="ch1", channel_type="email"),
            content=RichContent(body="<h1>Hello</h1>"),
        )
        result = await provider.send(event, to="user@example.com")

        assert result.success is True
        body = json.loads(transport.requests[0].content.decode())
        assert body["content"] == [{"type": "text/html", "value": "<h1>Hello</h1>"}]

    @pytest.mark.parametrize(
        ("message", "error"),
        [
            ("Invalid email address", "Invalid email address"),
            # A message that is no text is no error a result holds: the
            # refusal reads as unread, never raised (RMK-2404).
            (42, "invalid_request"),
        ],
    )
    async def test_send_api_error(self, message: object, error: str) -> None:
        provider = SendGridProvider(_config())
        provider._client = httpx2.AsyncClient(
            transport=_ErrorTransport(400, message),
        )

        event = make_event(body="test")
        result = await provider.send(event, to="user@example.com")

        assert result.success is False
        assert result.error == error
        assert result.metadata == {"retryable": False}

    @pytest.mark.asyncio
    async def test_send_rate_limited(self) -> None:
        provider = SendGridProvider(_config())
        provider._client = httpx2.AsyncClient(transport=_RateLimitTransport())

        event = make_event(body="test")
        result = await provider.send(event, to="user@example.com")

        assert result.success is False
        assert result.error == "rate_limit"

    @pytest.mark.asyncio
    async def test_send_http_status_error(self) -> None:
        provider = SendGridProvider(_config())
        provider._client = httpx2.AsyncClient(
            transport=_ErrorTransport(503, "Service unavailable"),
        )

        event = make_event(body="fail")
        result = await provider.send(event, to="user@example.com")

        assert result.success is False
        assert result.error == "http_503"


def _sent(content: EventContent) -> tuple[RoomEvent, _MockTransport, SendGridProvider]:
    transport = _MockTransport()
    provider = SendGridProvider(_config())
    provider._client = httpx2.AsyncClient(transport=transport)
    event = RoomEvent(
        room_id="r1",
        source=EventSource(channel_id="ch1", channel_type="email"),
        content=content,
    )
    return event, transport, provider


def _mail(transport: _MockTransport) -> dict[str, Any]:
    """What SendGrid was sent of the email: its bodies and its files."""
    body = json.loads(transport.requests[0].content.decode())
    return {key: body[key] for key in ("content", "attachments") if key in body}


def _bodies(text: str | None, html: str | None) -> list[dict[str, str]]:
    bodies = [("text/plain", text), ("text/html", html)]
    return [{"type": kind, "value": value} for kind, value in bodies if value is not None]


class TestSendGridMedia:
    """An email carries every media, every part of a composite in its place,
    in order: a link written in the bodies, a ``data:`` URI's bytes attached,
    a picture among them shown by its ``cid:``; RoomKit downloads nothing
    (RMK-2415). Each failed with ``empty_message``."""

    @pytest.mark.parametrize(
        ("content", "mail"),
        [
            pytest.param(
                MediaContent(url=_PICTURE, mime_type="image/png", caption="Look <here>"),
                {
                    "content": _bodies(
                        f"Look <here>\n{_PICTURE}",
                        '<p>Look &lt;here&gt;<br><img src="https://cdn.example.com/a.png'
                        '?w=1&amp;h=2" alt=""></p>',
                    )
                },
                id="linked-picture",
            ),
            pytest.param(
                MediaContent(url=_REPORT, mime_type="application/pdf", filename="report.pdf"),
                {"content": _bodies(_REPORT, f'<p><a href="{_REPORT}">report.pdf</a></p>')},
                id="linked-document",
            ),
            pytest.param(
                MediaContent(url=f"data:image/png;base64,{_PNG}", mime_type="image/png"),
                {
                    "content": _bodies("attachment.png", '<p><img src="cid:image-1" alt=""></p>'),
                    "attachments": [
                        {
                            "content": _PNG,
                            "type": "image/png",
                            "filename": "attachment.png",
                            "disposition": "inline",
                            "content_id": "image-1",
                        }
                    ],
                },
                id="data-picture-inline",
            ),
            pytest.param(
                # A type written with a space before it is a picture all the same.
                MediaContent(url=f"data: image/png;base64,{_PNG}", mime_type="image/png"),
                {
                    "content": _bodies("attachment.png", '<p><img src="cid:image-1" alt=""></p>'),
                    "attachments": [
                        {
                            "content": _PNG,
                            "type": " image/png",
                            "filename": "attachment.png",
                            "disposition": "inline",
                            "content_id": "image-1",
                        }
                    ],
                },
                id="data-picture-of-a-spaced-type",
            ),
            pytest.param(
                MediaContent(
                    url=f"data:application/pdf;base64,{_PDF}",
                    mime_type="application/pdf",
                    filename="report.pdf",
                    caption="Your report",
                ),
                {
                    "content": _bodies("Your report", None),
                    "attachments": [
                        {
                            "content": _PDF,
                            "type": "application/pdf",
                            "filename": "report.pdf",
                            "disposition": "attachment",
                        }
                    ],
                },
                id="data-document-attached",
            ),
            pytest.param(
                CompositeContent(
                    parts=[
                        TextContent(body="Here it is:\nall of it"),
                        MediaContent(url=f"data:image/png;base64,{_PNG}", mime_type="image/png"),
                        ToolCallContent(tool_name="lookup", tool_id="t1"),
                        CompositeContent(
                            parts=[
                                MediaContent(
                                    url=_PICTURE, mime_type="image/png", filename="b.png"
                                ),
                                MediaContent(
                                    url=f"data:image/png;base64,{_PNG}",
                                    mime_type="image/png",
                                    filename="c.png",
                                ),
                            ]
                        ),
                        RichContent(body="<b>Thanks</b>", format="html"),
                        TemplateContent(template_id="bye", body="Bye"),
                    ]
                ),
                {
                    "content": _bodies(
                        f"Here it is:\nall of it\nattachment.png\n{_PICTURE}\nc.png\nBye",
                        "<p>Here it is:<br>all of it</p>\n"
                        '<p><img src="cid:image-1" alt=""></p>\n'
                        '<p><img src="https://cdn.example.com/a.png?w=1&amp;h=2" alt="b.png">'
                        "</p>\n"
                        '<p><img src="cid:image-2" alt="c.png"></p>\n'
                        "<b>Thanks</b>\n"
                        "<p>Bye</p>",
                    ),
                    "attachments": [
                        {
                            "content": _PNG,
                            "type": "image/png",
                            "filename": name,
                            "disposition": "inline",
                            "content_id": content_id,
                        }
                        for name, content_id in (
                            ("attachment.png", "image-1"),
                            ("c.png", "image-2"),
                        )
                    ],
                },
                id="composite-in-order",
            ),
            pytest.param(
                CompositeContent(parts=[TextContent(body="Look:"), TextContent(body="here")]),
                {"content": _bodies("Look:\nhere", None)},
                id="composite-of-texts",
            ),
            # A rich text's plain text is its line of the plain-text body,
            # the HTML's alternative, alone and in a composite (RMK-2415).
            pytest.param(
                RichContent(body="<p>Hi</p>", format="html", plain_text="Hi"),
                {"content": _bodies("Hi", "<p>Hi</p>")},
                id="rich-text-with-its-plain-text",
            ),
            pytest.param(
                CompositeContent(
                    parts=[
                        RichContent(body="<p>Hi</p>", format="html", plain_text="Hi"),
                        MediaContent(
                            url=f"data:application/pdf;base64,{_PDF}", mime_type="application/pdf"
                        ),
                    ]
                ),
                {
                    "content": _bodies("Hi\nattachment.pdf", "<p>Hi</p>\n<p>attachment.pdf</p>"),
                    "attachments": [
                        {
                            "content": _PDF,
                            "type": "application/pdf",
                            "filename": "attachment.pdf",
                            "disposition": "attachment",
                        }
                    ],
                },
                id="rich-text-with-its-plain-text-and-a-document",
            ),
        ],
    )
    async def test_an_email_carries_every_part_in_order(
        self, content: EventContent, mail: dict[str, Any]
    ) -> None:
        event, transport, provider = _sent(content)
        result = await provider.send(event, to="user@example.com")
        assert result.success is True
        assert _mail(transport) == mail

    @pytest.mark.parametrize(
        "content",
        [
            # A reference (RFC §6.4) only the application resolves.
            MediaContent(url="media-store://pictures/0", mime_type="image/png"),
            CompositeContent(
                parts=[
                    TextContent(body="Here it is"),
                    MediaContent(url="data:image/png;base64,@@", mime_type="image/png"),
                ]
            ),
        ],
        ids=["reference", "corrupt-data-uri-in-a-composite"],
    )
    async def test_a_media_no_email_can_carry_is_refused_before_any_request(
        self, content: EventContent
    ) -> None:
        event, transport, provider = _sent(content)
        result = await provider.send(event, to="user@example.com")
        assert (result.success, result.error) == (False, "invalid_media")
        assert result.metadata == {"retryable": False}
        assert transport.requests == []

    @pytest.mark.parametrize(
        "content",
        [
            TemplateContent(template_id="code"),
            CompositeContent(parts=[ToolCallContent(tool_name="t", tool_id="1")]),
        ],
        ids=["template-without-a-body", "tool-call-alone"],
    )
    async def test_nothing_to_send_is_refused_before_any_request(
        self, content: EventContent
    ) -> None:
        """A part without text is left out, as every transport leaves it:
        a template without a body is no longer sent as the text ``None``."""
        event, transport, provider = _sent(content)
        result = await provider.send(event, to="user@example.com")
        assert (result.success, result.error) == (False, "empty_message")
        assert transport.requests == []

    async def test_a_composite_reaches_sendgrid_through_the_kit(self) -> None:
        """Through the kit, as an integrator sends it: a rich text, a
        picture given as a ``data:`` URI and a document's link reach
        SendGrid as one email, in order, the rich text's plain text its line
        of the plain-text body, and the delivery succeeds, where it failed
        with ``empty_message``."""
        transport = _MockTransport("msg-kit")
        provider = SendGridProvider(_config())
        provider._client = httpx2.AsyncClient(transport=transport)
        channel = EmailChannel("email", provider=provider)
        kit = RoomKit()
        kit.register_channel(WebSocketChannel("app"))
        kit.register_channel(channel)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "app")
        await kit.attach_channel(
            "r1", "email", metadata={channel.recipient_key: "alice@example.com"}
        )
        content = CompositeContent(
            parts=[
                RichContent(
                    body="<p><b>Your receipt</b></p>", format="html", plain_text="Your receipt"
                ),
                MediaContent(url=f"data:image/png;base64,{_PNG}", mime_type="image/png"),
                MediaContent(url=_REPORT, mime_type="application/pdf", filename="report.pdf"),
            ]
        )
        sent = await kit.send_event("r1", "app", content, participant_id="u1")
        stored = await kit.store.get_event(sent.id)
        await kit.close()
        assert stored is not None
        assert stored.delivery_results == {}
        body = json.loads(transport.requests[0].content.decode())
        assert body["personalizations"] == [{"to": [{"email": "alice@example.com"}]}]
        assert body["content"] == _bodies(
            f"Your receipt\nattachment.png\n{_REPORT}",
            "<p><b>Your receipt</b></p>\n"
            '<p><img src="cid:image-1" alt=""></p>\n'
            f'<p><a href="{_REPORT}">report.pdf</a></p>',
        )
        assert [
            (a["filename"], a["disposition"], a.get("content_id")) for a in body["attachments"]
        ] == [("attachment.png", "inline", "image-1")]
        assert base64.b64decode(body["attachments"][0]["content"]) == _PNG_BYTES
