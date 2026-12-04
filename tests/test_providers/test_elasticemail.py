"""Tests for the Elastic Email provider."""

from __future__ import annotations

import base64
from email.message import EmailMessage
from email.parser import BytesParser
from email.policy import default as email_policy
from typing import Any
from urllib.parse import parse_qsl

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
)
from roomkit.providers.elasticemail import ElasticEmailConfig, ElasticEmailProvider
from tests.conftest import make_event

_PICTURE = "https://cdn.example.com/a.png?w=1&h=2"
_REPORT = "https://cdn.example.com/report.pdf"
_PNG_BYTES = b"\x89PNG\r\n\x1a\n"
_PNG = base64.b64encode(_PNG_BYTES).decode()
_PDF_BYTES = b"%PDF-1.7"
_PDF = base64.b64encode(_PDF_BYTES).decode()
_FIELDS = ["apikey", "from", "to", "subject", "bodyText", "bodyHtml", "isTransactional"]


def _config(**overrides: Any) -> ElasticEmailConfig:
    defaults: dict[str, Any] = {
        "api_key": "secret-key",
        "from_email": "noreply@example.com",
    }
    defaults.update(overrides)
    return ElasticEmailConfig(**defaults)


def _success_response(txn_id: str = "txn-123") -> dict[str, Any]:
    return {"success": True, "data": {"transactionid": txn_id}}


def _error_response(error: str = "Unauthorized") -> dict[str, Any]:
    return {"success": False, "error": error}


class _MockTransport(httpx2.AsyncBaseTransport):
    """Captures requests and returns a canned JSON response."""

    def __init__(self, response_data: dict[str, Any]) -> None:
        self._data = response_data
        self.requests: list[httpx2.Request] = []

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        await request.aread()  # A multipart body streams until read.
        self.requests.append(request)
        return httpx2.Response(200, json=self._data, request=request)


class _StatusErrorTransport(httpx2.AsyncBaseTransport):
    def __init__(self, status_code: int = 500) -> None:
        self._status_code = status_code

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        resp = httpx2.Response(self._status_code, request=request, text="error")
        resp.raise_for_status()
        return resp  # pragma: no cover


class TestElasticEmailConfig:
    def test_defaults(self) -> None:
        cfg = _config()
        assert cfg.from_email == "noreply@example.com"
        assert cfg.is_transactional is True
        assert cfg.base_url == "https://api.elasticemail.com/v2/email/send"
        assert cfg.timeout == 30.0
        assert cfg.from_name is None


class TestElasticEmailProvider:
    @pytest.mark.asyncio
    async def test_send_success(self) -> None:
        transport = _MockTransport(_success_response("txn-42"))
        provider = ElasticEmailProvider(_config())
        provider._client = httpx2.AsyncClient(transport=transport)

        event = make_event(body="Hello!")
        result = await provider.send(event, to="user@example.com", subject="Hi")

        assert result.success is True
        assert result.provider_message_id == "txn-42"

        body = transport.requests[0].content.decode()
        assert "noreply%40example.com" in body or "noreply@example.com" in body
        assert "user%40example.com" in body or "user@example.com" in body

    @pytest.mark.asyncio
    async def test_send_passes_from_name(self) -> None:
        transport = _MockTransport(_success_response())
        provider = ElasticEmailProvider(_config(from_name="RoomKit"))
        provider._client = httpx2.AsyncClient(transport=transport)

        event = make_event(body="Hi")
        await provider.send(event, to="user@example.com")

        body = transport.requests[0].content.decode()
        assert "fromName=RoomKit" in body

    @pytest.mark.asyncio
    async def test_send_api_error(self) -> None:
        transport = _MockTransport(_error_response("Invalid API key"))
        provider = ElasticEmailProvider(_config())
        provider._client = httpx2.AsyncClient(transport=transport)

        event = make_event(body="test")
        result = await provider.send(event, to="user@example.com")

        assert result.success is False
        assert result.error == "Invalid API key"

    @pytest.mark.asyncio
    async def test_send_http_status_error(self) -> None:
        provider = ElasticEmailProvider(_config())
        provider._client = httpx2.AsyncClient(transport=_StatusErrorTransport(503))

        event = make_event(body="fail")
        result = await provider.send(event, to="user@example.com")

        assert result.success is False
        assert result.error == "http_503"

    @pytest.mark.asyncio
    async def test_send_rich_content_as_html(self) -> None:
        """A rich text that gives no plain text is sent as HTML alone: none
        is derived from its HTML (RMK-2415)."""
        transport = _MockTransport(_success_response())
        provider = ElasticEmailProvider(_config())
        provider._client = httpx2.AsyncClient(transport=transport)

        from roomkit.models.event import EventSource, RoomEvent

        event = RoomEvent(
            room_id="r1",
            source=EventSource(channel_id="ch1", channel_type="email"),
            content=RichContent(body="<h1>Hello</h1>"),
        )
        result = await provider.send(event, to="user@example.com")

        assert result.success is True
        fields, _ = _form(transport.requests[0])
        assert (fields["bodyText"], fields["bodyHtml"]) == ("", "<h1>Hello</h1>")

    @pytest.mark.asyncio
    async def test_send_overrides_from_address(self) -> None:
        transport = _MockTransport(_success_response())
        provider = ElasticEmailProvider(_config())
        provider._client = httpx2.AsyncClient(transport=transport)

        event = make_event(body="Hi")
        await provider.send(event, to="a@b.com", from_="custom@example.com")

        body = transport.requests[0].content.decode()
        assert "custom%40example.com" in body or "custom@example.com" in body


_File = tuple[str, str, str, bytes]


def _form(request: httpx2.Request) -> tuple[dict[str, str], list[_File]]:
    """The fields and the files Elastic Email was sent, the files as
    ``(field, filename, media type, bytes)``, in order."""
    content_type = request.headers["content-type"]
    if content_type == "application/x-www-form-urlencoded":
        return dict(parse_qsl(request.content.decode(), keep_blank_values=True)), []
    assert content_type.startswith("multipart/form-data; boundary=")
    head = f"Content-Type: {content_type}\r\n\r\n".encode()
    parsed = BytesParser(policy=email_policy).parsebytes(head + request.content)
    assert isinstance(parsed, EmailMessage)
    fields: dict[str, str] = {}
    files: list[_File] = []
    for part in parsed.iter_parts():
        assert isinstance(part, EmailMessage)
        name = str(part.get_param("name", header="content-disposition"))
        filename = part.get_filename()
        if filename is None:
            fields[name] = part.get_content()
        else:
            files.append((name, filename, part.get_content_type(), part.get_content()))
    return fields, files


def _sent(content: EventContent) -> tuple[RoomEvent, _MockTransport, ElasticEmailProvider]:
    transport = _MockTransport(_success_response())
    provider = ElasticEmailProvider(_config())
    provider._client = httpx2.AsyncClient(transport=transport)
    event = RoomEvent(
        room_id="r1",
        source=EventSource(channel_id="ch1", channel_type="email"),
        content=content,
    )
    return event, transport, provider


class TestElasticEmailMedia:
    """An email carries every media, every part of a composite in its place,
    in order: a link written in the bodies, a ``data:`` URI's bytes attached
    as a file of the form; RoomKit downloads nothing (RMK-2415). Each failed
    with ``empty_message``."""

    @pytest.mark.parametrize(
        ("content", "text", "html", "files"),
        [
            pytest.param(
                MediaContent(url=_PICTURE, mime_type="image/png", caption="Look <here>"),
                f"Look <here>\n{_PICTURE}",
                '<p>Look &lt;here&gt;<br><img src="https://cdn.example.com/a.png?w=1&amp;h=2"'
                ' alt=""></p>',
                [],
                id="linked-picture",
            ),
            pytest.param(
                MediaContent(url=_REPORT, mime_type="application/pdf", filename="report.pdf"),
                _REPORT,
                f'<p><a href="{_REPORT}">report.pdf</a></p>',
                [],
                id="linked-document",
            ),
            pytest.param(
                MediaContent(url=f"data:image/png;base64,{_PNG}", mime_type="image/png"),
                "attachment.png",
                "",
                [("filefoobarname", "attachment.png", "image/png", _PNG_BYTES)],
                id="data-picture-attached",
            ),
            pytest.param(
                MediaContent(
                    url=f"data:application/pdf;base64,{_PDF}",
                    mime_type="application/pdf",
                    filename="report.pdf",
                    caption="Your report",
                ),
                "Your report",
                "",
                [("filefoobarname", "report.pdf", "application/pdf", _PDF_BYTES)],
                id="data-document-attached",
            ),
            pytest.param(
                CompositeContent(
                    parts=[
                        TextContent(body="Here it is"),
                        MediaContent(url=f"data:image/png;base64,{_PNG}", mime_type="image/png"),
                        MediaContent(url=_PICTURE, mime_type="image/png", filename="b.png"),
                        MediaContent(
                            url=f"data:application/pdf;base64,{_PDF}",
                            mime_type="application/pdf",
                            filename="report.pdf",
                        ),
                        RichContent(body="<b>Thanks</b>", format="html"),
                    ]
                ),
                f"Here it is\nattachment.png\n{_PICTURE}\nreport.pdf",
                "<p>Here it is</p>\n"
                "<p>attachment.png</p>\n"
                '<p><img src="https://cdn.example.com/a.png?w=1&amp;h=2" alt="b.png"></p>\n'
                "<p>report.pdf</p>\n"
                "<b>Thanks</b>",
                [
                    ("filefoobarname", "attachment.png", "image/png", _PNG_BYTES),
                    ("filefoobarname", "report.pdf", "application/pdf", _PDF_BYTES),
                ],
                id="composite-in-order",
            ),
            pytest.param(
                CompositeContent(parts=[TextContent(body="Look:"), TextContent(body="here")]),
                "Look:\nhere",
                "",
                [],
                id="composite-of-texts",
            ),
            # A rich text's plain text is its line of the plain-text body,
            # the HTML's alternative, alone and in a composite (RMK-2415).
            pytest.param(
                RichContent(body="<p>Hi</p>", format="html", plain_text="Hi"),
                "Hi",
                "<p>Hi</p>",
                [],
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
                "Hi\nattachment.pdf",
                "<p>Hi</p>\n<p>attachment.pdf</p>",
                [("filefoobarname", "attachment.pdf", "application/pdf", _PDF_BYTES)],
                id="rich-text-with-its-plain-text-and-a-document",
            ),
        ],
    )
    async def test_an_email_carries_every_part_in_order(
        self, content: EventContent, text: str, html: str, files: list[_File]
    ) -> None:
        event, transport, provider = _sent(content)
        result = await provider.send(event, to="user@example.com")
        assert result.success is True
        fields, sent_files = _form(transport.requests[0])
        # The same fields, in the same order, whether files ride along or not.
        assert list(fields) == _FIELDS
        assert (fields["bodyText"], fields["bodyHtml"], sent_files) == (text, html, files)

    @pytest.mark.parametrize(
        ("url", "mime_type"),
        [
            # A reference (RFC §6.4) only the application resolves.
            ("media-store://pictures/0", "image/png"),
            ("data:image/png;base64,@@", "image/png"),
            # A media type no form part's header can hold.
            (f"data:image/png\x01;base64,{_PNG}", "image/png"),
            (f"data:;base64,{_PNG}", "image/png\x7f"),
        ],
        ids=["reference", "corrupt-data-uri", "control-in-uri-type", "control-in-declared-type"],
    )
    async def test_a_media_no_email_can_carry_is_refused_before_any_request(
        self, url: str, mime_type: str
    ) -> None:
        media = MediaContent(url=url, mime_type=mime_type)
        content = CompositeContent(parts=[TextContent(body="Here it is"), media])
        event, transport, provider = _sent(content)
        result = await provider.send(event, to="user@example.com")
        assert (result.success, result.error) == (False, "invalid_media")
        assert result.metadata == {"retryable": False}
        assert transport.requests == []

    async def test_a_template_without_a_body_is_refused_before_any_request(self) -> None:
        """A part without text is left out, as every transport leaves it: a
        template without a body is no longer sent as the text ``None``."""
        event, transport, provider = _sent(TemplateContent(template_id="code"))
        result = await provider.send(event, to="user@example.com")
        assert (result.success, result.error) == (False, "empty_message")
        assert transport.requests == []

    async def test_a_composite_reaches_elastic_email_through_the_kit(self) -> None:
        """Through the kit, as an integrator sends it: a rich text, a
        document given as a ``data:`` URI and a picture's link reach Elastic
        Email as one email, in order, the rich text's plain text its line of
        the plain-text body, and the delivery succeeds, where it failed with
        ``empty_message``."""
        transport = _MockTransport(_success_response("txn-kit"))
        provider = ElasticEmailProvider(_config())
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
                MediaContent(
                    url=f"data:application/pdf;base64,{_PDF}",
                    mime_type="application/pdf",
                    filename="receipt.pdf",
                ),
                MediaContent(url=_PICTURE, mime_type="image/png"),
            ]
        )
        sent = await kit.send_event("r1", "app", content, participant_id="u1")
        stored = await kit.store.get_event(sent.id)
        await kit.close()
        assert stored is not None
        assert stored.delivery_results == {}
        fields, files = _form(transport.requests[0])
        assert fields["to"] == "alice@example.com"
        assert fields["bodyText"] == f"Your receipt\nreceipt.pdf\n{_PICTURE}"
        assert fields["bodyHtml"] == (
            "<p><b>Your receipt</b></p>\n"
            "<p>receipt.pdf</p>\n"
            '<p><img src="https://cdn.example.com/a.png?w=1&amp;h=2" alt=""></p>'
        )
        assert files == [("filefoobarname", "receipt.pdf", "application/pdf", _PDF_BYTES)]
