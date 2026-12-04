"""Tests for the Facebook Messenger provider."""

from __future__ import annotations

import base64
import json
from email.message import EmailMessage
from email.parser import BytesParser
from email.policy import default as email_policy
from typing import Any

import httpx2
import pytest

from roomkit import RoomKit
from roomkit.channels import MessengerChannel, WebSocketChannel
from roomkit.models.channel import RetryPolicy
from roomkit.models.enums import ChannelType
from roomkit.models.event import (
    CompositeContent,
    EventContent,
    EventSource,
    MediaContent,
    RoomEvent,
    TextContent,
)
from roomkit.providers.messenger import (
    FacebookMessengerProvider,
    MessengerConfig,
    parse_messenger_webhook,
)
from tests.conftest import make_event

PICTURE = "https://cdn.example.com/p/0.jpg"
# A one-pixel PNG, as RoomKit carries an image it holds the bytes of.
PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    "+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def _config(**overrides: Any) -> MessengerConfig:
    defaults: dict[str, Any] = {"page_access_token": "token-123"}
    defaults.update(overrides)
    return MessengerConfig(**defaults)


def _success_response(message_id: str = "mid.123") -> dict[str, Any]:
    return {"recipient_id": "user-1", "message_id": message_id}


def _error_response(
    code: int = 190, message: str = "Invalid OAuth access token"
) -> dict[str, Any]:
    return {"error": {"message": message, "type": "OAuthException", "code": code}}


class _MockTransport(httpx2.AsyncBaseTransport):
    def __init__(self, response_data: dict[str, Any], status: int = 200) -> None:
        self._data = response_data
        self._status = status
        self.requests: list[httpx2.Request] = []

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        await request.aread()
        self.requests.append(request)
        return httpx2.Response(self._status, json=self._data, request=request)


class _Graph(httpx2.AsyncBaseTransport):
    """A fake Send API answering each request with the next of *answers*
    (status, JSON body), its last answer repeated."""

    def __init__(self, *answers: tuple[int, Any]) -> None:
        self._answers = list(answers)
        self.requests: list[httpx2.Request] = []

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        status, body = self._answers[min(len(self.requests), len(self._answers)) - 1]
        return httpx2.Response(status, json=body, request=request)


def _provider(transport: httpx2.AsyncBaseTransport) -> FacebookMessengerProvider:
    provider = FacebookMessengerProvider(_config())
    provider._client = httpx2.AsyncClient(transport=transport)
    return provider


def _event(content: EventContent) -> RoomEvent:
    return RoomEvent(
        room_id="r1",
        source=EventSource(channel_id="fb", channel_type=ChannelType.MESSENGER),
        content=content,
    )


def _messages(transport: _MockTransport | _Graph) -> list[dict[str, Any]]:
    """The ``message`` of each JSON request the Send API was sent."""
    return [json.loads(request.content)["message"] for request in transport.requests]


def _form(request: httpx2.Request) -> dict[str, EmailMessage]:
    """The parts of a ``multipart/form-data`` request, by name."""
    head = f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode()
    parsed = BytesParser(policy=email_policy).parsebytes(head + request.content)
    assert isinstance(parsed, EmailMessage)
    return {
        str(part.get_param("name", header="content-disposition")): part
        for part in parsed.iter_parts()
        if isinstance(part, EmailMessage)
    }


def _attachment(kind: str, url: str) -> dict[str, Any]:
    return {"attachment": {"type": kind, "payload": {"url": url}}}


class TestMessengerConfig:
    def test_defaults(self) -> None:
        cfg = _config()
        assert cfg.api_version == "v21.0"
        assert cfg.timeout == 30.0

    def test_base_url(self) -> None:
        cfg = _config(api_version="v22.0")
        assert cfg.base_url == "https://graph.facebook.com/v22.0/me/messages"


class TestFacebookMessengerProvider:
    @pytest.mark.asyncio
    async def test_send_success(self) -> None:
        transport = _MockTransport(_success_response("mid.42"))
        provider = FacebookMessengerProvider(_config())
        provider._client = httpx2.AsyncClient(transport=transport)

        event = make_event(body="Hello!")
        result = await provider.send(event, to="user-1")

        assert result.success is True
        assert result.provider_message_id == "mid.42"
        assert result.metadata == {"sent_message_ids": ["mid.42"]}

        req = transport.requests[0]
        body = json.loads(req.content)
        assert body["recipient"]["id"] == "user-1"
        assert body["message"]["text"] == "Hello!"
        assert body["messaging_type"] == "RESPONSE"

    @pytest.mark.asyncio
    async def test_send_passes_access_token(self) -> None:
        transport = _MockTransport(_success_response())
        provider = FacebookMessengerProvider(_config())
        provider._client = httpx2.AsyncClient(transport=transport)

        event = make_event(body="Hi")
        await provider.send(event, to="user-1")

        req = transport.requests[0]
        assert req.headers["Authorization"] == "Bearer token-123"
        # Token must NOT appear in the URL (security: avoid log exposure)
        assert "access_token" not in str(req.url)

    @pytest.mark.asyncio
    async def test_send_graph_api_error(self) -> None:
        transport = _MockTransport(_error_response(190, "Invalid token"), status=401)
        provider = FacebookMessengerProvider(_config())
        provider._client = httpx2.AsyncClient(transport=transport)

        event = make_event(body="test")
        result = await provider.send(event, to="user-1")

        assert result.success is False
        assert result.error == "graph_190"
        assert result.metadata["message"] == "Invalid token"

    @pytest.mark.parametrize(
        ("mime_type", "kind"),
        [
            ("image/jpeg", "image"),
            ("video/mp4", "video"),
            ("audio/mpeg", "audio"),
            ("application/pdf", "file"),
            (" Image/PNG", "image"),
        ],
    )
    async def test_a_media_is_sent_as_an_attachment_of_its_kind(
        self, mime_type: str, kind: str
    ) -> None:
        """A media goes out as the Send API's attachment, of the type its
        MIME type names, where nothing was sent (``empty_message``)."""
        transport = _MockTransport(_success_response("mid.7"))
        url = "https://cdn.example.com/f/0"
        content = MediaContent(url=url, mime_type=mime_type)
        result = await _provider(transport).send(_event(content), to="user-1")
        assert result.success
        assert result.provider_message_id == "mid.7"
        assert _messages(transport) == [_attachment(kind, url)]

    @pytest.mark.parametrize("nested", [False, True])
    async def test_a_composite_sends_its_parts_in_order_a_caption_after_its_media(
        self, nested: bool
    ) -> None:
        """A message carries a text or an attachment, never both: each part
        of a composite is a message, in order, a composite's own parts
        included, and a media's caption the text after its attachment. The
        result names the first message, and lists every message's id."""
        transport = _Graph(*[(200, _success_response(f"mid.{n}")) for n in (1, 2, 3)])
        media = MediaContent(url=PICTURE, mime_type="image/jpeg", caption="Look")
        parts: list[EventContent] = [TextContent(body="Here it is"), media]
        content = CompositeContent(parts=[CompositeContent(parts=parts)] if nested else parts)
        result = await _provider(transport).send(_event(content), to="user-1")
        assert result.success
        assert result.provider_message_id == "mid.1"
        assert result.metadata == {"sent_message_ids": ["mid.1", "mid.2", "mid.3"]}
        assert _messages(transport) == [
            {"text": "Here it is"},
            _attachment("image", PICTURE),
            {"text": "Look"},
        ]

    @pytest.mark.parametrize(
        "first",
        [{"recipient_id": "user-1"}, {"message_id": None}, {"message_id": ""}],
    )
    async def test_the_result_names_the_first_message_meta_gives_an_id(
        self, first: dict[str, Any]
    ) -> None:
        """A first message Meta answers without an id names nothing: the
        result names the next one that has an id."""
        transport = _Graph((200, first), (200, _success_response("mid.2")))
        media = MediaContent(url=PICTURE, mime_type="image/jpeg", caption="Look")
        result = await _provider(transport).send(_event(media), to="user-1")
        assert result.success
        assert result.provider_message_id == "mid.2"

    @pytest.mark.parametrize("caption", [None, ""])
    async def test_a_media_without_a_caption_is_its_attachment_alone(
        self, caption: str | None
    ) -> None:
        transport = _MockTransport(_success_response())
        media = MediaContent(url=PICTURE, mime_type="image/jpeg", caption=caption)
        result = await _provider(transport).send(_event(media), to="user-1")
        assert result.success
        assert _messages(transport) == [_attachment("image", PICTURE)]

    @pytest.mark.parametrize("more", [False, True], ids=["captioned-media", "composite"])
    @pytest.mark.parametrize(
        ("answer", "error", "said"),
        [
            ((400, _error_response(100, "Bad")), "graph_100", {"message": "Bad"}),
            ((200, ["not", "an", "object"]), "invalid_response", {}),
        ],
        ids=["refused", "unreadable"],
    )
    async def test_a_message_refused_after_another_went_out_ends_the_send_final(
        self, answer: tuple[int, Any], error: str, said: dict[str, Any], more: bool
    ) -> None:
        """A message the Send API refuses, or answers unreadably, ends the
        send, no message after it sent. Once one went out its failure is
        final, naming the ones sent: a retry sends the whole event again
        (RMK-2404). An unreadable answer raised out of send(), retried with
        the messages before it (RMK-2416)."""
        transport = _Graph((200, _success_response()), answer)
        media = MediaContent(url=PICTURE, mime_type="image/jpeg", caption="Look")
        content = CompositeContent(parts=[media, TextContent(body="And more")]) if more else media
        result = await _provider(transport).send(_event(content), to="user-1")
        assert result.success is False
        assert result.error == error
        assert result.provider_message_id == "mid.123"
        assert result.metadata == {
            **said,
            "retryable": False,
            "sent_message_ids": ["mid.123"],
        }
        assert _messages(transport) == [_attachment("image", PICTURE), {"text": "Look"}]

    @pytest.mark.parametrize(
        ("url", "mime_type", "filename", "kind", "uploaded"),
        [
            (f"data:image/png;base64,{PNG}", "image/png", None, "image", "attachment.png"),
            (f"data:image/png;base64,{PNG}", "image/png", "photo.png", "image", "photo.png"),
            # A data: URI that names no type is uploaded as the media's.
            (f"data:;base64,{PNG}", "application/pdf", None, "file", "attachment.pdf"),
            # A tab is the one control character a form part's header holds.
            (f"data:image/png\t;base64,{PNG}", "image/png", "photo.png", "image", "photo.png"),
        ],
    )
    async def test_a_data_uri_is_uploaded_as_the_attachment_s_file(
        self, url: str, mime_type: str, filename: str | None, kind: str, uploaded: str
    ) -> None:
        """A ``data:`` URI is no URL the Send API fetches: its bytes are
        uploaded with the message, as the form's ``filedata``, under the
        media's name or ``attachment.<subtype>``."""
        transport = _MockTransport(_success_response("mid.9"))
        content = MediaContent(url=url, mime_type=mime_type, filename=filename)
        result = await _provider(transport).send(_event(content), to="user-1")
        assert result.success
        assert result.provider_message_id == "mid.9"
        [request] = transport.requests
        assert request.headers["Authorization"] == "Bearer token-123"
        form = _form(request)
        assert list(form) == ["recipient", "messaging_type", "message", "filedata"]
        assert json.loads(form["recipient"].get_content()) == {"id": "user-1"}
        assert form["messaging_type"].get_content() == "RESPONSE"
        # The message as Python's json.dumps writes it, which Rust mirrors.
        message = f'{{"attachment": {{"type": "{kind}", "payload": {{}}}}}}'
        assert form["message"].get_content() == message
        upload = form["filedata"]
        assert upload.get_filename() == uploaded
        assert upload.get_content_type() == mime_type
        assert upload.get_content() == base64.b64decode(PNG)

    @pytest.mark.parametrize(
        ("url", "mime_type"),
        [
            ("data:image/png;base64,@@", "image/png"),
            # A reference (RFC §6.4) the application resolves: Meta cannot fetch it.
            ("media-store://pictures/0", "image/png"),
            # A media type no form part's header can hold.
            (f"data:image/png\x01;base64,{PNG}", "image/png"),
            (f"data:;base64,{PNG}", "image/png\x7f"),
        ],
    )
    async def test_a_media_meta_cannot_take_is_refused_before_any_request(
        self, url: str, mime_type: str
    ) -> None:
        """A media Meta cannot be sent fails the event with ``invalid_media``
        before any request, the parts before it in a composite unsent."""
        transport = _MockTransport(_success_response())
        media = MediaContent(url=url, mime_type=mime_type)
        content = CompositeContent(parts=[TextContent(body="Here it is"), media])
        result = await _provider(transport).send(_event(content), to="user-1")
        assert result.success is False
        assert result.error == "invalid_media"
        # A retry would meet the same media (RMK-2402).
        assert result.metadata == {"retryable": False}
        assert transport.requests == []

    async def test_a_captioned_picture_reaches_messenger_through_the_kit(self) -> None:
        """Through the kit, as an integrator sends it: a picture with its
        caption reaches Messenger as an attachment and a text, and the
        delivery succeeds, where it failed with ``empty_message``."""
        transport = _Graph((200, _success_response("mid.1")), (200, _success_response("mid.2")))
        channel = MessengerChannel("fb", provider=_provider(transport))
        kit = RoomKit()
        kit.register_channel(WebSocketChannel("app"))
        kit.register_channel(channel)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "app")
        await kit.attach_channel("r1", "fb", metadata={channel.recipient_key: "user-1"})
        content = MediaContent(url=PICTURE, mime_type="image/jpeg", caption="Look")
        sent = await kit.send_event("r1", "app", content, participant_id="u1")
        stored = await kit.store.get_event(sent.id)
        await kit.close()
        assert stored is not None
        # A delivery set that all succeeded records nothing on the event.
        assert stored.delivery_results == {}
        assert _messages(transport) == [_attachment("image", PICTURE), {"text": "Look"}]
        assert json.loads(transport.requests[0].content)["recipient"] == {"id": "user-1"}


# The Graph error codes Meta documents as a temporary failure (1, 2, 341,
# 368) or a rate limit (4, 17, 32, 613, 80001, 80006; and 9, "User is
# performing too many actions", subcode 2018352, a rate limit on the
# Messenger Platform's error codes page): Meta sends them under a 400 as
# well.
_TRANSIENT_GRAPH_CODES = (1, 2, 4, 9, 17, 32, 341, 368, 613, 80001, 80006)


class TestMessengerRefusals:
    @pytest.mark.parametrize(
        ("status", "body", "retried"),
        [
            *[(400, _error_response(code, "Try later"), True) for code in _TRANSIENT_GRAPH_CODES],
            (400, _error_response(100, "Invalid parameter"), False),
            (401, _error_response(190, "Invalid OAuth access token"), False),
            (403, _error_response(10, "Permission denied"), False),
            (400, _error_response(551, "This person isn't available right now"), False),
            # JSON's true is no Graph code, though Python reads it as 1.
            (400, {"error": {"message": "Try later", "code": True}}, False),
            (502, _error_response(100, "Bad gateway"), True),
            (503, "Service Unavailable", True),
            (429, "Too Many Requests", True),
            (400, "Bad Request", False),
        ],
        ids=[
            *[f"graph-{code}" for code in _TRANSIENT_GRAPH_CODES],
            *["graph-100", "graph-190", "graph-10", "graph-551", "graph-code-true"],
            "graph-100-under-502",
            *["http-503", "http-429", "http-400"],
        ],
    )
    async def test_a_retry_policy_replays_only_a_refusal_meta_calls_transient(
        self, status: int, body: Any, retried: bool
    ) -> None:
        """A refusal is retryable when Meta documents its Graph error code as
        temporary or as a rate limit, or when its HTTP status is transient
        (RFC §6.7); any other is final (RMK-2416). Every refusal declared
        nothing, so a binding's retry policy sent each one again."""
        transport = _Graph((status, body))

        failed = await _failed_under_retries(transport)

        assert len(transport.requests) == (3 if retried else 1)
        assert failed["status"] == "failed"
        assert failed["error"]["retryable"] is retried

    @pytest.mark.parametrize(
        "answer",
        [
            {"content": b"<html>captive portal</html>"},
            {"json": ["not", "an", "object"]},
            {"json": {"recipient_id": "user-1", "message_id": 42}},
        ],
        ids=["html", "json-list", "message-id-no-text"],
    )
    async def test_a_send_answered_unreadably_is_not_retried(self, answer: dict[str, Any]) -> None:
        """A 2xx the provider cannot read may have been delivered: final
        ``invalid_response``, so that a retry policy never sends it twice, as
        Telegram's (RMK-2416). It raised out of ``send()``, recorded
        retryable, and was sent with each attempt."""
        requests: list[httpx2.Request] = []

        def handle(request: httpx2.Request) -> httpx2.Response:
            requests.append(request)
            return httpx2.Response(200, request=request, **answer)

        failed = await _failed_under_retries(httpx2.MockTransport(handle))

        assert len(requests) == 1
        assert failed["status"] == "failed"
        assert (failed["error"]["code"], failed["error"]["retryable"]) == (
            "invalid_response",
            False,
        )


async def _failed_under_retries(transport: httpx2.AsyncBaseTransport) -> dict[str, Any]:
    """The failed delivery of a text to Messenger through *transport*, sent
    through the kit to a binding with a retry policy (2 retries)."""
    channel = MessengerChannel("fb", provider=_provider(transport))
    kit = RoomKit()
    kit.register_channel(WebSocketChannel("app"))
    kit.register_channel(channel)
    await kit.create_room(room_id="r1")
    await kit.attach_channel("r1", "app")
    await kit.attach_channel(
        "r1",
        "fb",
        metadata={channel.recipient_key: "user-1"},
        retry_policy=RetryPolicy(max_retries=2, base_delay_seconds=0.001),
    )
    sent = await kit.send_event("r1", "app", TextContent(body="Hi"), participant_id="u1")
    stored = await kit.store.get_event(sent.id)
    await kit.close()
    assert stored is not None
    return stored.delivery_results["fb"]


class TestParseMessengerWebhook:
    def test_parse_text_message(self) -> None:
        payload = {
            "object": "page",
            "entry": [
                {
                    "id": "page-1",
                    "time": 1700000000000,
                    "messaging": [
                        {
                            "sender": {"id": "sender-1"},
                            "recipient": {"id": "page-1"},
                            "timestamp": 1700000000000,
                            "message": {
                                "mid": "mid.abc",
                                "text": "Hello from Messenger",
                            },
                        }
                    ],
                }
            ],
        }
        messages = parse_messenger_webhook(payload, channel_id="msg-main")

        assert len(messages) == 1
        msg = messages[0]
        assert msg.channel_id == "msg-main"
        assert msg.sender_id == "sender-1"
        assert isinstance(msg.content, TextContent)
        assert msg.content.body == "Hello from Messenger"
        assert msg.external_id == "mid.abc"
        assert msg.idempotency_key == "mid.abc"
        assert msg.metadata["recipient_id"] == "page-1"

    def test_parse_skips_delivery_receipts(self) -> None:
        payload = {
            "entry": [
                {
                    "messaging": [
                        {
                            "sender": {"id": "s1"},
                            "recipient": {"id": "p1"},
                            "delivery": {"mids": ["mid.1"]},
                        }
                    ]
                }
            ]
        }
        messages = parse_messenger_webhook(payload, channel_id="msg-main")
        assert messages == []

    def test_parse_multiple_messages(self) -> None:
        payload = {
            "entry": [
                {
                    "messaging": [
                        {
                            "sender": {"id": "s1"},
                            "recipient": {"id": "p1"},
                            "timestamp": 1,
                            "message": {"mid": "m1", "text": "first"},
                        },
                        {
                            "sender": {"id": "s2"},
                            "recipient": {"id": "p1"},
                            "timestamp": 2,
                            "message": {"mid": "m2", "text": "second"},
                        },
                    ]
                }
            ]
        }
        messages = parse_messenger_webhook(payload, channel_id="msg-main")
        assert len(messages) == 2
        assert messages[0].content.body == "first"  # type: ignore[union-attr]
        assert messages[1].content.body == "second"  # type: ignore[union-attr]

    def test_parse_empty_payload(self) -> None:
        messages = parse_messenger_webhook({}, channel_id="msg-main")
        assert messages == []


class TestMessengerSignatureVerification:
    """Tests for FacebookMessengerProvider.verify_signature()."""

    def test_verify_valid_signature(self) -> None:
        import hashlib
        import hmac as hmac_mod

        provider = FacebookMessengerProvider(_config(app_secret="secret123"))
        payload = b'{"entry": []}'
        digest = hmac_mod.new(b"secret123", payload, hashlib.sha256).hexdigest()
        signature = f"sha256={digest}"

        assert provider.verify_signature(payload, signature) is True

    def test_verify_invalid_signature(self) -> None:
        provider = FacebookMessengerProvider(_config(app_secret="secret123"))
        payload = b'{"entry": []}'

        assert provider.verify_signature(payload, "sha256=bad_signature") is False

    def test_verify_no_app_secret(self) -> None:
        provider = FacebookMessengerProvider(_config())

        with pytest.raises(ValueError, match="app_secret must be provided"):
            provider.verify_signature(b"payload", "sha256=anything")

    def test_verify_missing_prefix(self) -> None:
        import hashlib
        import hmac as hmac_mod

        provider = FacebookMessengerProvider(_config(app_secret="secret123"))
        payload = b'{"entry": []}'
        digest = hmac_mod.new(b"secret123", payload, hashlib.sha256).hexdigest()

        # Valid digest but without the "sha256=" prefix
        assert provider.verify_signature(payload, digest) is False
