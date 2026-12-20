"""Tests for the SendGrid provider."""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

from roomkit import RoomKit
from roomkit.channels import EmailChannel, WebSocketChannel
from roomkit.models.event import (
    CompositeContent,
    EditContent,
    EventContent,
    EventSource,
    MediaContent,
    RichContent,
    RoomEvent,
    SystemContent,
    TemplateContent,
    TextContent,
    ToolCallContent,
)
from roomkit.providers.sendgrid import SendGridConfig, SendGridProvider
from tests.conftest import make_event
from tests.test_providers.email_wire import Mailbox, email_server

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


@pytest.fixture
async def mailbox(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Mailbox]:
    async with email_server(monkeypatch, lambda **kw: SendGridProvider(_config(**kw))) as wire:
        wire.status = 202
        wire.message_id = "msg-42"
        yield wire


class TestSendGridConfig:
    def test_defaults(self) -> None:
        cfg = _config()
        assert cfg.from_email == "noreply@example.com"
        assert cfg.base_url == "https://api.sendgrid.com/v3/mail/send"
        assert cfg.timeout == 30.0
        assert cfg.from_name is None


class TestSendGridProvider:
    async def test_send_success(self, mailbox: Mailbox) -> None:
        provider = mailbox.provider()

        marker = object()
        event = make_event(body="Hello!", metadata={"local": marker})
        event.source.raw_payload["bytes"] = b"\xff"
        result = await provider.send(event, to="user@example.com", subject="Hi")

        assert result.success is True
        assert result.provider_message_id == "msg-42"
        assert event.metadata["local"] is marker
        assert event.source.raw_payload == {"bytes": b"\xff"}

        # Verify JSON payload structure
        body = json.loads(mailbox.requests[0].content.decode())
        assert body["personalizations"] == [{"to": [{"email": "user@example.com"}]}]
        assert body["from"] == {"email": "noreply@example.com"}
        assert body["subject"] == "Hi"
        assert body["content"] == [{"type": "text/plain", "value": "Hello!"}]

    async def test_only_mail_fields_cross_the_native_boundary(self, mailbox: Mailbox) -> None:
        marker = object()
        system = SystemContent(body="Hello", data={"binary": b"\xff"})
        rich = RichContent(
            body="<b>World</b>",
            plain_text="World",
            buttons=[{"action": marker}],
            cards=[{"x": marker}],
        )
        tool = ToolCallContent(tool_name="local", tool_id="1", result=marker)
        event = _event(CompositeContent(parts=[system, CompositeContent(parts=[rich, tool])]))
        result = await mailbox.provider().send(event, to="user@example.com")

        assert result.success
        assert _mail(mailbox) == {"content": _bodies("Hello\nWorld", "<p>Hello</p>\n<b>World</b>")}
        assert system.data["binary"] == b"\xff"
        assert rich.buttons[0]["action"] is marker
        assert rich.cards[0]["x"] is marker
        assert tool.result is marker

    async def test_ignores_empty_source_participant(self, mailbox: Mailbox) -> None:
        event = make_event(body="Hello", participant_id="")
        result = await mailbox.provider().send(event, to="user@example.com")
        assert result.success
        assert _mail(mailbox) == {"content": _bodies("Hello", None)}
        assert event.source.participant_id == ""

    async def test_send_bearer_auth(self, mailbox: Mailbox) -> None:
        provider = mailbox.provider()

        event = make_event(body="Hi")
        await provider.send(event, to="user@example.com")

        auth_header = mailbox.requests[0].headers["authorization"]
        assert auth_header == "Bearer sg-secret-key"

    async def test_send_passes_from_name(self, mailbox: Mailbox) -> None:
        provider = mailbox.provider(from_name="RoomKit")

        event = make_event(body="Hi")
        await provider.send(event, to="user@example.com")

        body = json.loads(mailbox.requests[0].content.decode())
        assert body["from"] == {"email": "noreply@example.com", "name": "RoomKit"}

    async def test_send_overrides_from_address(self, mailbox: Mailbox) -> None:
        provider = mailbox.provider()

        event = make_event(body="Hi")
        await provider.send(event, to="a@b.com", from_="custom@example.com")

        body = json.loads(mailbox.requests[0].content.decode())
        assert body["from"]["email"] == "custom@example.com"

    async def test_send_rich_content_as_html(self, mailbox: Mailbox) -> None:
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
        body = json.loads(mailbox.requests[0].content.decode())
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
    async def test_send_api_error(self, mailbox: Mailbox, message: object, error: str) -> None:
        mailbox.status = 400
        mailbox.response = {"errors": [{"message": message}]}
        provider = mailbox.provider()

        event = make_event(body="test")
        result = await provider.send(event, to="user@example.com")

        assert result.success is False
        assert result.error == error
        assert result.metadata == {"retryable": False}

    @pytest.mark.parametrize(
        ("status", "error", "retryable"),
        [(403, "http_403", False), (429, "rate_limit", True), (503, "http_503", True)],
    )
    async def test_send_http_status_error(
        self, mailbox: Mailbox, status: int, error: str, retryable: bool
    ) -> None:
        mailbox.status = status
        result = await mailbox.provider().send(make_event(body="fail"), to="user@example.com")
        assert result.success is False
        assert result.error == error
        assert result.metadata["retryable"] is retryable


def _event(content: EventContent) -> RoomEvent:
    return RoomEvent(
        room_id="r1",
        source=EventSource(channel_id="ch1", channel_type="email"),
        content=content,
    )


def _mail(mailbox: Mailbox) -> dict[str, Any]:
    """What SendGrid was sent of the email: its bodies and its files."""
    body = json.loads(mailbox.requests[0].content.decode())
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
        self, mailbox: Mailbox, content: EventContent, mail: dict[str, Any]
    ) -> None:
        event = _event(content)
        provider = mailbox.provider()
        result = await provider.send(event, to="user@example.com")
        assert result.success is True
        assert _mail(mailbox) == mail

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
        self, mailbox: Mailbox, content: EventContent
    ) -> None:
        event = _event(content)
        provider = mailbox.provider()
        result = await provider.send(event, to="user@example.com")
        assert (result.success, result.error) == (False, "invalid_media")
        assert result.metadata == {"retryable": False}
        assert mailbox.requests == []

    @pytest.mark.parametrize(
        "content",
        [
            TemplateContent(template_id="code"),
            CompositeContent(parts=[ToolCallContent(tool_name="t", tool_id="1")]),
            EditContent(
                target_event_id="before",
                new_content=SystemContent(body="Not a new message", data={"local": object()}),
            ),
        ],
        ids=["template-without-a-body", "tool-call-alone", "edit"],
    )
    async def test_nothing_to_send_is_refused_before_any_request(
        self, mailbox: Mailbox, content: EventContent
    ) -> None:
        """A part without text is left out, as every transport leaves it:
        a template without a body is no longer sent as the text ``None``."""
        event = _event(content)
        provider = mailbox.provider()
        result = await provider.send(event, to="user@example.com")
        assert (result.success, result.error) == (False, "empty_message")
        assert result.metadata["retryable"] is False
        assert mailbox.requests == []

    async def test_a_composite_reaches_sendgrid_through_the_kit(self, mailbox: Mailbox) -> None:
        """Through the kit, as an integrator sends it: a rich text, a
        picture given as a ``data:`` URI and a document's link reach
        SendGrid as one email, in order, the rich text's plain text its line
        of the plain-text body, and the delivery succeeds, where it failed
        with ``empty_message``."""
        mailbox.message_id = "msg-kit"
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
                MediaContent(url=f"data:image/png;base64,{_PNG}", mime_type="image/png"),
                MediaContent(url=_REPORT, mime_type="application/pdf", filename="report.pdf"),
            ]
        )
        sent = await kit.send_event("r1", "app", content, participant_id="u1")
        stored = await kit.store.get_event(sent.id)
        await kit.close()
        assert stored is not None
        assert stored.delivery_results == {}
        body = json.loads(mailbox.requests[0].content.decode())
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
