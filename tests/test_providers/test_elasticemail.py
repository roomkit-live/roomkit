"""Tests for the Elastic Email provider."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from email.message import EmailMessage
from email.parser import BytesParser
from email.policy import default as email_policy
from importlib.util import find_spec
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
from tests.environment_proxies import set_proxy_environment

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


class _Mailbox:
    """Record real provider requests without sending any mail."""

    def __init__(self) -> None:
        self.url = ""
        self.requests: list[httpx2.Request] = []
        self.response = _success_response()
        self.status = 200
        self.providers: list[ElasticEmailProvider] = []

    def provider(self, **overrides: Any) -> ElasticEmailProvider:
        provider = ElasticEmailProvider(_config(base_url=self.url, **overrides))
        self.providers.append(provider)
        return provider

    async def receive(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            request, headers = head.split(b"\r\n", 1)
            assert request.startswith(b"POST /send ")
            message = BytesParser(policy=email_policy).parsebytes(headers)
            body = await reader.readexactly(int(message["Content-Length"]))
            self.requests.append(
                httpx2.Request("POST", self.url, headers=message.items(), content=body)
            )
            reply = json.dumps(self.response).encode()
            response = (
                f"HTTP/1.1 {self.status} Reply\r\n"
                f"Content-Length: {len(reply)}\r\nConnection: close\r\n\r\n"
            )
            writer.write(response.encode() + reply)
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()


@pytest.fixture
async def mailbox(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_Mailbox]:
    if find_spec("roomkit_providers") is None:
        pytest.skip("requires the optional roomkit-providers wheel")
    set_proxy_environment(monkeypatch)
    wire = _Mailbox()
    async with await asyncio.start_server(wire.receive, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        wire.url = f"http://127.0.0.1:{port}/send"
        try:
            yield wire
        finally:
            for provider in wire.providers:
                await provider.close()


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
    async def test_send_success(self, mailbox: _Mailbox) -> None:
        mailbox.response = _success_response("txn-42")
        provider = mailbox.provider()

        event = make_event(body="Hello!")
        result = await provider.send(event, to="user@example.com", subject="Hi")

        assert result.success is True
        assert result.provider_message_id == "txn-42"

        body = mailbox.requests[0].content.decode()
        assert "noreply%40example.com" in body or "noreply@example.com" in body
        assert "user%40example.com" in body or "user@example.com" in body

    @pytest.mark.asyncio
    async def test_send_ignores_private_event_data(self, mailbox: _Mailbox) -> None:
        marker = object()
        event = make_event(body="Hello!", metadata={"trace": marker})
        event.source.raw_payload["bytes"] = b"\xff"
        event.delivery_results["other"] = marker
        event.channel_data.extra["local"] = marker

        result = await mailbox.provider().send(event, to="user@example.com")

        assert result.success is True
        fields, _ = _form(mailbox.requests[0])
        assert fields["bodyText"] == "Hello!"
        assert event.metadata["trace"] is marker
        assert event.source.raw_payload == {"bytes": b"\xff"}
        assert event.delivery_results["other"] is marker
        assert event.channel_data.extra["local"] is marker

    @pytest.mark.asyncio
    async def test_send_passes_from_name(self, mailbox: _Mailbox) -> None:
        provider = mailbox.provider(from_name="RoomKit")

        event = make_event(body="Hi")
        await provider.send(event, to="user@example.com")

        body = mailbox.requests[0].content.decode()
        assert "fromName=RoomKit" in body

    @pytest.mark.asyncio
    async def test_send_api_error(self, mailbox: _Mailbox) -> None:
        mailbox.response = _error_response("Invalid API key")
        provider = mailbox.provider()

        event = make_event(body="test")
        result = await provider.send(event, to="user@example.com")

        assert result.success is False
        assert result.error == "Invalid API key"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("status", "error", "retryable"),
        [
            (400, "invalid_request", False),
            (403, "http_403", False),
            (429, "rate_limit", True),
            (503, "http_503", True),
        ],
    )
    async def test_send_http_status_error(
        self, mailbox: _Mailbox, status: int, error: str, retryable: bool
    ) -> None:
        provider = mailbox.provider()
        mailbox.status = status

        event = make_event(body="fail")
        result = await provider.send(event, to="user@example.com")

        assert result.success is False
        assert result.error == error
        assert result.metadata["retryable"] is retryable

    @pytest.mark.parametrize("stall", [False, True], ids=["disconnect", "timeout"])
    async def test_no_response_is_a_failed_delivery(self, mailbox: _Mailbox, stall: bool) -> None:
        async def no_reply(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                await reader.readuntil(b"\r\n\r\n")
                if stall:
                    # Wait for the client's deadline to close the connection.
                    await reader.read()
            finally:
                writer.close()
                await writer.wait_closed()

        async with await asyncio.start_server(no_reply, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            mailbox.url = f"http://127.0.0.1:{port}/send"
            provider = mailbox.provider(timeout=0.25 if stall else 2)
            async with asyncio.timeout(5):
                result = await provider.send(make_event(body="Hello"), to="user@example.com")
        assert result.success is False
        assert result.error
        if stall:
            assert result.error == "timeout"

    @pytest.mark.asyncio
    async def test_send_rich_content_as_html(self, mailbox: _Mailbox) -> None:
        """A rich text that gives no plain text is sent as HTML alone: none
        is derived from its HTML (RMK-2415)."""
        provider = mailbox.provider()

        event = RoomEvent(
            room_id="r1",
            source=EventSource(channel_id="ch1", channel_type="email"),
            content=RichContent(body="<h1>Hello</h1>"),
        )
        result = await provider.send(event, to="user@example.com")

        assert result.success is True
        fields, _ = _form(mailbox.requests[0])
        assert (fields["bodyText"], fields["bodyHtml"]) == ("", "<h1>Hello</h1>")

    @pytest.mark.asyncio
    async def test_send_overrides_from_address(self, mailbox: _Mailbox) -> None:
        provider = mailbox.provider()

        event = make_event(body="Hi")
        await provider.send(event, to="a@b.com", from_="custom@example.com")

        body = mailbox.requests[0].content.decode()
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


def _event(content: EventContent) -> RoomEvent:
    return RoomEvent(
        room_id="r1",
        source=EventSource(channel_id="ch1", channel_type="email"),
        content=content,
    )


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
        self, mailbox: _Mailbox, content: EventContent, text: str, html: str, files: list[_File]
    ) -> None:
        provider = mailbox.provider()
        event = _event(content)
        result = await provider.send(event, to="user@example.com")
        assert result.success is True
        fields, sent_files = _form(mailbox.requests[0])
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
        self, mailbox: _Mailbox, url: str, mime_type: str
    ) -> None:
        media = MediaContent(url=url, mime_type=mime_type)
        content = CompositeContent(parts=[TextContent(body="Here it is"), media])
        provider = mailbox.provider()
        event = _event(content)
        result = await provider.send(event, to="user@example.com")
        assert (result.success, result.error) == (False, "invalid_media")
        assert result.metadata == {"retryable": False}
        assert mailbox.requests == []

    async def test_a_template_without_a_body_is_refused_before_any_request(
        self, mailbox: _Mailbox
    ) -> None:
        """A part without text is left out, as every transport leaves it: a
        template without a body is no longer sent as the text ``None``."""
        provider = mailbox.provider()
        event = _event(TemplateContent(template_id="code"))
        result = await provider.send(event, to="user@example.com")
        assert (result.success, result.error) == (False, "empty_message")
        assert result.metadata["retryable"] is False
        assert mailbox.requests == []

    async def test_a_composite_reaches_elastic_email_through_the_kit(
        self, mailbox: _Mailbox
    ) -> None:
        """Through the kit, as an integrator sends it: a rich text, a
        document given as a ``data:`` URI and a picture's link reach Elastic
        Email as one email, in order, the rich text's plain text its line of
        the plain-text body, and the delivery succeeds, where it failed with
        ``empty_message``."""
        mailbox.response = _success_response("txn-kit")
        provider = mailbox.provider()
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
        fields, files = _form(mailbox.requests[0])
        assert fields["to"] == "alice@example.com"
        assert fields["bodyText"] == f"Your receipt\nreceipt.pdf\n{_PICTURE}"
        assert fields["bodyHtml"] == (
            "<p><b>Your receipt</b></p>\n"
            "<p>receipt.pdf</p>\n"
            '<p><img src="https://cdn.example.com/a.png?w=1&amp;h=2" alt=""></p>'
        )
        assert files == [("filefoobarname", "receipt.pdf", "application/pdf", _PDF_BYTES)]
