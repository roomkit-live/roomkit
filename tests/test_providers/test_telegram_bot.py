"""Tests for the Telegram Bot provider."""

from __future__ import annotations

import base64
import json
import sys
from collections.abc import Callable
from email.message import EmailMessage
from email.parser import BytesParser
from email.policy import default as email_policy
from typing import Any

import httpx2
import pytest

from roomkit import RoomKit
from roomkit.channels import TelegramChannel, WebSocketChannel
from roomkit.models.channel import RetryPolicy
from roomkit.models.enums import ChannelType, EventType
from roomkit.models.event import (
    AudioContent,
    CompositeContent,
    DeleteContent,
    EditContent,
    EventContent,
    EventSource,
    LocationContent,
    MediaContent,
    RichContent,
    RoomEvent,
    SystemContent,
    TemplateContent,
    TextContent,
    ToolCallContent,
    VideoContent,
)
from roomkit.providers.telegram import (
    TelegramBotProvider,
    TelegramConfig,
)
from tests.conftest import make_event, make_media_event
from tests.test_providers.sms_wire import SMSWire
from tests.test_providers.sms_wire import requires_sms as requires_native


def _config(**overrides: Any) -> TelegramConfig:
    defaults: dict[str, Any] = {"bot_token": "123456:ABC-DEF"}
    defaults.update(overrides)
    return TelegramConfig(**defaults)


def _ok_response(message_id: int = 42) -> dict[str, Any]:
    return {
        "ok": True,
        "result": {
            "message_id": message_id,
            "chat": {"id": 100},
        },
    }


def _error_response(error_code: int = 401, description: str = "Unauthorized") -> dict[str, Any]:
    return {"ok": False, "error_code": error_code, "description": description}


class _MockTransport(httpx2.AsyncBaseTransport):
    def __init__(self, response_data: dict[str, Any], status: int = 200) -> None:
        self._data = response_data
        self._status = status
        self.requests: list[httpx2.Request] = []

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return httpx2.Response(self._status, json=self._data, request=request)


class _BytesTransport(httpx2.AsyncBaseTransport):
    """Serves raw bytes — the shape of a Telegram file download, not JSON."""

    def __init__(self, content: bytes, status: int = 200) -> None:
        self._content = content
        self._status = status
        self.requests: list[httpx2.Request] = []

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return httpx2.Response(self._status, content=self._content, request=request)


class _MethodTransport(httpx2.AsyncBaseTransport):
    """Succeeds for every Bot API method except those named in ``errors``,
    which fail once the first ``passes`` requests went out; the messages sent
    are numbered from 70."""

    def __init__(self, errors: dict[str, int] | None = None, *, passes: int = 0) -> None:
        self._errors = errors or {}
        self._passes = passes
        self.requests: list[httpx2.Request] = []

    @property
    def methods(self) -> list[str]:
        return [request.url.path.rsplit("/", 1)[-1] for request in self.requests]

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        # A multipart upload streams its body: read it, as a server would.
        await request.aread()
        self.requests.append(request)
        for method, code in self._errors.items():
            if f"/{method}" in str(request.url) and len(self.requests) > self._passes:
                return httpx2.Response(code, json=_error_response(code), request=request)
        if request.url.path.endswith(("/deleteMessage", "/deleteMessages")):
            return httpx2.Response(200, json={"ok": True, "result": True}, request=request)
        message_id = 70 + len(self.requests) - 1
        return httpx2.Response(200, json=_ok_response(message_id), request=request)


def _refused(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(400, json=_error_response(400, "Bad Request"), request=request)


def _timed_out(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ReadTimeout("timed out", request=request)


def _connection_lost(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ReadError("connection reset", request=request)


def _unreadable(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(200, content=b"<html>captive portal</html>", request=request)


def _unavailable(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(500, json=_error_response(500, "Server Error"), request=request)


def _gateway_page(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(504, content=b"<html>Gateway Timeout</html>", request=request)


class _ScriptedTransport(httpx2.AsyncBaseTransport):
    """Answers each request with the next of *answers*, in order."""

    def __init__(self, *answers: Callable[[httpx2.Request], httpx2.Response]) -> None:
        self._answers = list(answers)
        self.requests: list[httpx2.Request] = []

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self._answers.pop(0)(request)


def _telegram_says(description: str) -> Callable[[httpx2.Request], httpx2.Response]:
    """Telegram's refusal of a request, in *description*."""

    def refused(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(400, json=_error_response(400, description), request=request)

    return refused


def _sent_70(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(200, json=_ok_response(70), request=request)


# What Telegram's Bot API server answers a change already made
# (tdlib/telegram-bot-api, Client.cpp): an edit to the text the message
# holds, MESSAGE_NOT_MODIFIED; a delete of a message it cannot find, the
# check of "message to delete".
_NOT_MODIFIED = (
    "Bad Request: message is not modified: specified new message content and reply markup "
    "are exactly the same as a current content and reply markup of the message"
)
_NOT_FOUND = "Bad Request: message to delete not found"


def _event(content: EventContent) -> RoomEvent:
    return RoomEvent(
        room_id="r1",
        source=EventSource(channel_id="telegram", channel_type=ChannelType.TELEGRAM),
        content=content,
    )


def _kept_ids(stored: RoomEvent | None) -> list[str]:
    """The Telegram ids a delivery that succeeded kept on *stored*, which a
    change of it names (RFC §5.13)."""
    assert stored is not None
    kept = stored.delivery_results["telegram"]
    assert kept["status"] == "sent"
    return kept["provider_result"]["metadata"]["sent_message_ids"]


async def _kit_sending_to(provider: TelegramBotProvider) -> RoomKit:
    """A kit whose room ``r1`` delivers what ``app`` sends to chat 9 through
    *provider*, retrying twice."""
    telegram = TelegramChannel("telegram", provider=provider)
    kit = RoomKit()
    kit.register_channel(WebSocketChannel("app"))
    kit.register_channel(telegram)
    await kit.create_room(room_id="r1")
    await kit.attach_channel("r1", "app")
    await kit.attach_channel(
        "r1",
        "telegram",
        metadata={telegram.recipient_key: "9"},
        retry_policy=RetryPolicy(max_retries=2, base_delay_seconds=0.001),
    )
    return kit


class TestTelegramConfig:
    def test_base_url(self) -> None:
        cfg = _config(bot_token="111:AAA")
        assert cfg.base_url == "https://api.telegram.org/bot111:AAA"


@requires_native
class TestTelegramBotProvider:
    @pytest.mark.asyncio
    async def test_send_text_success(self, sms_wire: SMSWire) -> None:
        transport = _MockTransport(_ok_response(42))
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)

        event = make_event(body="Hello!")
        result = await provider.send(event, to="12345")

        assert result.success is True
        assert result.provider_message_id == "42"

        req = transport.requests[0]
        body = json.loads(req.content)
        assert body["chat_id"] == "12345"
        assert body["text"] == "Hello!"
        assert "/sendMessage" in str(req.url)

    @pytest.mark.asyncio
    async def test_send_photo(self, sms_wire: SMSWire) -> None:
        transport = _MockTransport(_ok_response(43))
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)

        event = make_media_event(
            url="https://example.com/photo.jpg",
            mime_type="image/jpeg",
            caption="A photo",
        )
        result = await provider.send(event, to="12345")

        assert result.success is True
        req = transport.requests[0]
        body = json.loads(req.content)
        assert body["photo"] == "https://example.com/photo.jpg"
        assert body["caption"] == "A photo"
        assert "/sendPhoto" in str(req.url)

    @pytest.mark.asyncio
    async def test_send_document(self, sms_wire: SMSWire) -> None:
        transport = _MockTransport(_ok_response(44))
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)

        event = make_media_event(
            url="https://example.com/file.pdf",
            mime_type="application/pdf",
        )
        result = await provider.send(event, to="12345")

        assert result.success is True
        req = transport.requests[0]
        body = json.loads(req.content)
        assert body["document"] == "https://example.com/file.pdf"
        assert "/sendDocument" in str(req.url)

    @pytest.mark.asyncio
    async def test_send_location(self, sms_wire: SMSWire) -> None:
        transport = _MockTransport(_ok_response(45))
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)

        from roomkit.models.enums import ChannelType
        from roomkit.models.event import EventSource, RoomEvent

        event = RoomEvent(
            room_id="r1",
            source=EventSource(channel_id="ch1", channel_type=ChannelType.TELEGRAM),
            content=LocationContent(latitude=48.8566, longitude=2.3522),
        )
        result = await provider.send(event, to="12345")

        assert result.success is True
        req = transport.requests[0]
        body = json.loads(req.content)
        assert body["latitude"] == 48.8566
        assert body["longitude"] == 2.3522
        assert "/sendLocation" in str(req.url)

    @pytest.mark.asyncio
    async def test_send_video(self, sms_wire: SMSWire) -> None:
        transport = _MockTransport(_ok_response(46))
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)

        from roomkit.models.enums import ChannelType
        from roomkit.models.event import EventSource, RoomEvent

        event = RoomEvent(
            room_id="r1",
            source=EventSource(channel_id="ch1", channel_type=ChannelType.TELEGRAM),
            content=VideoContent(url="https://example.com/video.mp4"),
        )
        result = await provider.send(event, to="12345")

        assert result.success is True
        req = transport.requests[0]
        body = json.loads(req.content)
        assert body["video"] == "https://example.com/video.mp4"
        assert "/sendVideo" in str(req.url)

    @pytest.mark.asyncio
    async def test_send_audio(self, sms_wire: SMSWire) -> None:
        transport = _MockTransport(_ok_response(47))
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)

        from roomkit.models.enums import ChannelType
        from roomkit.models.event import EventSource, RoomEvent

        event = RoomEvent(
            room_id="r1",
            source=EventSource(channel_id="ch1", channel_type=ChannelType.TELEGRAM),
            content=AudioContent(url="https://example.com/audio.mp3"),
        )
        result = await provider.send(event, to="12345")

        assert result.success is True
        req = transport.requests[0]
        body = json.loads(req.content)
        assert body["audio"] == "https://example.com/audio.mp3"
        assert "/sendAudio" in str(req.url)

    @pytest.mark.parametrize(
        ("error_code", "status", "retryable"),
        [
            (401, 401, False),
            (400, 400, False),
            (403, 403, False),
            (429, 429, True),
            (502, 502, True),
            (400, 200, False),
            (429, 200, True),
        ],
        ids=["401", "400", "403", "429", "502", "400-in-a-200", "429-in-a-200"],
    )
    async def test_send_api_error(
        self, sms_wire: SMSWire, error_code: int, status: int, retryable: bool
    ) -> None:
        """Telegram's refusal, declared retryable by the status it stands
        for: a rate limit or a server error may pass on a retry, any other
        refusal is final (RMK-2404)."""
        transport = _MockTransport(_error_response(error_code, "Unauthorized"), status=status)
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)

        event = make_event(body="test")
        result = await provider.send(event, to="12345")

        assert result.success is False
        assert result.error == f"telegram_{error_code}"
        assert result.metadata == {"description": "Unauthorized", "retryable": retryable}

    @pytest.mark.asyncio
    async def test_close(self, sms_wire: SMSWire) -> None:
        provider = sms_wire.provider(TelegramBotProvider, _config())
        await provider.close()
        # Should not raise


@requires_native
class TestTelegramInboundFiles:
    """An inbound file_id is only useful if the side holding the token can resolve it."""

    @pytest.mark.asyncio
    async def test_get_file_returns_path(self, sms_wire: SMSWire) -> None:
        transport = _MockTransport(
            {
                "ok": True,
                "result": {
                    "file_id": "AwACAgIAAxkBAAIC",
                    "file_unique_id": "AgADbQ4AAlOZAUo",
                    "file_size": 8342,
                    "file_path": "voice/file_3.oga",
                },
            }
        )
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)

        path = await provider.get_file("AwACAgIAAxkBAAIC")

        assert path == "voice/file_3.oga"
        req = transport.requests[0]
        assert "/getFile" in str(req.url)
        assert json.loads(req.content) == {"file_id": "AwACAgIAAxkBAAIC"}

    @pytest.mark.asyncio
    async def test_get_file_too_big_returns_none(self, sms_wire: SMSWire) -> None:
        """Telegram enforces the 20 MB download ceiling on getFile itself."""
        transport = _MockTransport(
            _error_response(400, "Bad Request: file is too big"), status=400
        )
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)

        assert await provider.get_file("huge_file_id") is None

    @pytest.mark.asyncio
    async def test_get_file_missing_path_returns_none(self, sms_wire: SMSWire) -> None:
        transport = _MockTransport({"ok": True, "result": {"file_id": "x"}})
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)

        assert await provider.get_file("x") is None

    @pytest.mark.asyncio
    async def test_download_file_returns_bytes(self, sms_wire: SMSWire) -> None:
        audio = b"OggS\x00\x02voice-note-bytes"
        transport = _BytesTransport(audio)
        provider = sms_wire.scripted(TelegramBotProvider, _config(bot_token="111:AAA"), transport)

        data = await provider.download_file("voice/file_3.oga")

        assert data == audio
        assert transport.requests[0].url.path == "/file/bot111:AAA/voice/file_3.oga"

    @pytest.mark.asyncio
    async def test_download_file_error_returns_none(self, sms_wire: SMSWire) -> None:
        provider = sms_wire.scripted(
            TelegramBotProvider, _config(), _BytesTransport(b"", status=404)
        )

        assert await provider.download_file("voice/gone.oga") is None

    @pytest.mark.asyncio
    async def test_failures_never_log_the_bot_token(
        self, sms_wire: SMSWire, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Every Bot API URL embeds the token and must stay out of the logs."""
        token = "999888:SUPER-SECRET-TOKEN"
        provider = sms_wire.scripted(
            TelegramBotProvider, _config(bot_token=token), _BytesTransport(b"", status=404)
        )

        with caplog.at_level("WARNING", logger="roomkit.providers.telegram"):
            assert await provider.get_file("some_file_id") is None
            assert await provider.download_file("voice/file_3.oga") is None

        assert len(sms_wire.requests) == 2
        assert len(caplog.records) == 2
        assert token not in caplog.text
        assert "SUPER-SECRET-TOKEN" not in caplog.text


@requires_native
class TestTelegramMarkdown:
    """The model emits CommonMark; it must reach Telegram as formatting, not syntax."""

    @pytest.mark.asyncio
    async def test_markdown_renders_to_entities(self, sms_wire: SMSWire) -> None:
        transport = _MockTransport(_ok_response(50))
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)

        md = "## Titre\n\n| A | B |\n|---|---|\n| x | y |\n\n**gras** et du texte."
        result = await provider.send(make_event(body=md), to="999")

        assert result.success is True
        assert len(transport.requests) == 1
        body = json.loads(transport.requests[0].content)
        assert body["chat_id"] == "999"
        # Markdown markers are gone — formatting rides on entities, not syntax.
        assert "##" not in body["text"]
        assert "**" not in body["text"]
        # Entities (not parse_mode) carry the formatting, so Telegram never re-parses.
        assert "parse_mode" not in body
        types = {e["type"] for e in body["entities"]}
        assert "pre" in types  # the table became a monospace block
        assert types & {"bold", "underline"}  # the heading/bold became real formatting

    @pytest.mark.asyncio
    async def test_long_message_splits_into_chunks(self, sms_wire: SMSWire) -> None:
        transport = _MockTransport(_ok_response(51))
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)

        long_body = "\n\n".join(f"Paragraphe {i} " + "mot " * 40 for i in range(120))
        result = await provider.send(make_event(body=long_body), to="1")

        assert result.success is True
        assert result.provider_message_id == "51"
        assert len(transport.requests) > 1
        for req in transport.requests:
            assert "/sendMessage" in str(req.url)
            assert len(json.loads(req.content)["text"]) <= 4096

    @pytest.mark.asyncio
    async def test_renders_entities_without_a_python_formatter(
        self, sms_wire: SMSWire, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        transport = _MockTransport(_ok_response(52))
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)

        monkeypatch.setitem(sys.modules, "telegramify_markdown", None)

        md = "## Titre\n\nLe **corps**."
        result = await provider.send(make_event(body=md), to="7")

        assert result.success is True
        body = json.loads(transport.requests[0].content)
        assert "corps" in body["text"] and "**" not in body["text"]
        assert body["entities"]

    @pytest.mark.asyncio
    async def test_short_code_block_stays_inline(self, sms_wire: SMSWire) -> None:
        transport = _MockTransport(_ok_response(54))
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)

        md = "Exemple:\n```python\nprint('hi')\n```\nVoilà."
        result = await provider.send(make_event(body=md), to="5")

        assert result.success is True
        # A small snippet renders inline, not as a file download.
        assert len(transport.requests) == 1
        req = transport.requests[0]
        assert "/sendDocument" not in str(req.url)
        body = json.loads(req.content)
        assert any(e["type"] in {"pre", "code"} for e in body["entities"])

    @pytest.mark.asyncio
    async def test_large_code_block_sent_as_document(self, sms_wire: SMSWire) -> None:
        transport = _MockTransport(_ok_response(55))
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)

        code = "\n".join(f"line_{i} = {i}" for i in range(80))
        md = f"Code:\n```python\n{code}\n```\nFin."
        result = await provider.send(make_event(body=md), to="6")

        assert result.success is True
        doc_reqs = [r for r in transport.requests if "/sendDocument" in str(r.url)]
        assert len(doc_reqs) == 1
        # A large dump is uploaded as multipart file bytes, not a JSON text body.
        assert "multipart/form-data" in doc_reqs[0].headers.get("content-type", "")

    @pytest.mark.asyncio
    async def test_rich_content_renders_entities_with_keyboard(self, sms_wire: SMSWire) -> None:
        from roomkit.models.enums import ChannelType
        from roomkit.models.event import EventSource, RichContent, RoomEvent

        transport = _MockTransport(_ok_response(53))
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)

        event = RoomEvent(
            room_id="r1",
            source=EventSource(channel_id="ch1", channel_type=ChannelType.TELEGRAM),
            content=RichContent(
                body="**Approuver** la demande ?",
                buttons=[{"text": "Oui", "callback_data": "ok"}],
            ),
        )
        result = await provider.send(event, to="3")

        assert result.success is True
        body = json.loads(transport.requests[0].content)
        assert "**" not in body["text"]
        assert any(e["type"] == "bold" for e in body["entities"])
        assert body["reply_markup"]["inline_keyboard"][0][0]["text"] == "Oui"


@requires_native
class TestTelegramRichMessages:
    """Opt-in Bot API 10.1 Rich Messages, with fallback to entity formatting."""

    TABLE_MD = "## T\n\n| A | B |\n|---|---|\n| 1 | 2 |"

    @pytest.mark.asyncio
    async def test_uses_send_rich_message_when_enabled(self, sms_wire: SMSWire) -> None:
        transport = _MethodTransport()
        provider = sms_wire.scripted(TelegramBotProvider, _config(rich_messages=True), transport)

        result = await provider.send(make_event(body=self.TABLE_MD), to="9")

        assert result.success is True
        urls = [str(r.url) for r in transport.requests]
        assert any("/sendRichMessage" in u for u in urls)
        assert not any("/sendMessage" in u for u in urls)
        body = json.loads(transport.requests[0].content)
        # The table reaches Telegram as a native rich block, not monospace text.
        assert "<table>" in body["rich_message"]["html"]

    @pytest.mark.asyncio
    async def test_default_does_not_use_rich_messages(self, sms_wire: SMSWire) -> None:
        transport = _MethodTransport()
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)

        result = await provider.send(make_event(body=self.TABLE_MD), to="9")

        assert result.success is True
        assert not any("/sendRichMessage" in str(r.url) for r in transport.requests)

    @pytest.mark.asyncio
    async def test_falls_back_to_entities_on_api_error(self, sms_wire: SMSWire) -> None:
        transport = _MethodTransport(errors={"sendRichMessage": 400})
        provider = sms_wire.scripted(TelegramBotProvider, _config(rich_messages=True), transport)

        result = await provider.send(make_event(body=self.TABLE_MD), to="9")

        assert result.success is True
        urls = [str(r.url) for r in transport.requests]
        assert any("/sendRichMessage" in u for u in urls)  # tried rich first
        assert any("/sendMessage" in u for u in urls)  # then fell back, nothing lost

    @pytest.mark.parametrize(
        ("answer", "methods", "failed"),
        [
            (_refused, ["sendRichMessage", "sendMessage"], False),
            (_unavailable, ["sendRichMessage", "sendMessage"], False),
            (_gateway_page, ["sendRichMessage", "sendMessage"], False),
            (_timed_out, ["sendRichMessage"], True),
            (_connection_lost, ["sendRichMessage"], True),
            (_unreadable, ["sendRichMessage"], True),
        ],
        ids=[
            *["refused", "server-error", "gateway-page"],
            *["timeout", "connection-lost", "unreadable"],
        ],
    )
    @pytest.mark.parametrize("after_a_picture", [False, True], ids=["text", "composite"])
    async def test_a_first_rich_message_falls_back_only_once_refused(
        self,
        sms_wire: SMSWire,
        answer: Callable[[httpx2.Request], httpx2.Response],
        methods: list[str],
        failed: bool,
        after_a_picture: bool,
    ) -> None:
        """The entity path sends the text again, so it follows a first rich
        message answered with a refusal, any HTTP error status: Telegram's
        own, a 5xx included, or a gateway's page, which RMK-2404 treats as a
        message not sent. A timeout, a lost connection or an answer the
        provider cannot read ends the send (RMK-2414); each fell back and
        could reach the chat twice. The same holds for a text after a
        composite's picture (RMK-2415), the text's first rich message the
        one that counts."""
        sent: list[str] = []

        def handle(request: httpx2.Request) -> httpx2.Response:
            method = request.url.path.rsplit("/", 1)[-1]
            sent.append(method)
            if method == "sendRichMessage":
                return answer(request)
            return httpx2.Response(200, json=_ok_response(), request=request)

        provider = sms_wire.scripted(
            TelegramBotProvider, _config(rich_messages=True), httpx2.MockTransport(handle)
        )
        telegram = TelegramChannel("telegram", provider=provider)
        kit = RoomKit()
        kit.register_channel(WebSocketChannel("app"))
        kit.register_channel(telegram)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "app")
        await kit.attach_channel("r1", "telegram", metadata={telegram.recipient_key: "9"})

        content: EventContent = TextContent(body=self.TABLE_MD)
        if after_a_picture:
            picture = MediaContent(url="https://cdn.example.com/a.png", mime_type="image/png")
            content = CompositeContent(parts=[picture, content])
        event = await kit.send_event("r1", "app", content, participant_id="u1")
        stored = await kit.store.get_event(event.id)
        await kit.close()

        assert sent == ["sendPhoto"] * after_a_picture + methods
        assert stored is not None
        assert stored.delivery_results["telegram"]["status"] == ("failed" if failed else "sent")

    @pytest.mark.asyncio
    async def test_renders_rich_messages_without_a_python_formatter(
        self, sms_wire: SMSWire, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "telegramify_markdown", None)
        transport = _MethodTransport()
        provider = sms_wire.scripted(TelegramBotProvider, _config(rich_messages=True), transport)

        result = await provider.send(make_event(body=self.TABLE_MD), to="9")

        assert result.success is True
        assert [r.url.path for r in transport.requests] == ["/bot123456:ABC-DEF/sendRichMessage"]


# Bodies Telegram gets as several messages: a long text in six, a text around
# a large code block as a text, a document and a text, and with rich messages
# a long text in two.
_LONG = "\n\n".join(f"Paragraphe {i} " + "mot " * 40 for i in range(120))
_CODE = "Code:\n```python\n" + "\n".join(f"line_{i} = {i}" for i in range(80)) + "\n```\nFin."
_RICH_LONG = "\n\n".join(f"Paragraphe {i}" for i in range(600))
_PNG = "https://cdn.example.com/a.png"
_PICTURE = MediaContent(url=_PNG, mime_type="image/png")


@requires_native
class TestTelegramSplitSends:
    """A send that goes out as several messages fails as a whole: a retry
    re-sends every part, so once one went out the failure is final (RMK-2404)."""

    @pytest.mark.parametrize(
        ("content", "rich", "failing", "passes", "sent"),
        [
            (TextContent(body=_LONG), False, "sendMessage", 0, []),
            (TextContent(body=_LONG), False, "sendMessage", 1, ["70"]),
            (TextContent(body=_LONG), False, "sendMessage", 3, ["70", "71", "72"]),
            (TextContent(body=_CODE), False, "sendDocument", 0, ["70"]),
            (TextContent(body=_RICH_LONG), True, "sendRichMessage", 1, ["70"]),
            # A composite's parts, one after the other (RMK-2415): every
            # message of a text split in three, then of a picture.
            (
                CompositeContent(parts=[TextContent(body=_CODE), _PICTURE]),
                False,
                "sendPhoto",
                0,
                ["70", "71", "72"],
            ),
            (
                CompositeContent(parts=[_PICTURE, TextContent(body=_LONG)]),
                False,
                "sendMessage",
                2,
                ["70", "71"],
            ),
        ],
        ids=[
            "first-part",
            "second-part",
            "fourth-part",
            "code-as-document",
            "rich-messages",
            "composite-after-a-split-text",
            "composite-within-a-split-text",
        ],
    )
    async def test_a_failure_after_a_part_went_out_is_final_and_keeps_the_ids(
        self,
        sms_wire: SMSWire,
        content: EventContent,
        rich: bool,
        failing: str,
        passes: int,
        sent: list[str],
    ) -> None:
        transport = _MethodTransport(errors={failing: 503}, passes=passes)
        provider = sms_wire.scripted(TelegramBotProvider, _config(rich_messages=rich), transport)

        result = await provider.send(_event(content), to="9")
        await provider.close()

        assert result.success is False
        assert len(transport.requests) == len(sent) + 1
        if sent:
            assert result.provider_message_id == sent[0]
            assert result.metadata["sent_message_ids"] == sent
            assert result.metadata["retryable"] is False
        else:
            # Nothing went out: the refusal as Telegram declared it.
            assert result.provider_message_id is None
            assert result.metadata == {"description": "Unauthorized", "retryable": True}

    @pytest.mark.parametrize(
        ("body", "rich"),
        [(_LONG, False), (_CODE, False), (_RICH_LONG, True)],
        ids=["long-text", "code-as-document", "rich-messages"],
    )
    async def test_a_send_that_went_out_whole_names_its_first_message(
        self, sms_wire: SMSWire, body: str, rich: bool
    ) -> None:
        transport = _MethodTransport()
        provider = sms_wire.scripted(TelegramBotProvider, _config(rich_messages=rich), transport)

        result = await provider.send(make_event(body=body), to="9")
        await provider.close()

        assert len(transport.requests) > 1
        assert (result.success, result.provider_message_id) == (True, "70")
        sent = [str(70 + n) for n in range(len(transport.requests))]
        assert result.metadata == {"sent_message_ids": sent}

    @pytest.mark.parametrize(
        ("content", "failing", "methods"),
        [
            (TextContent(body=_CODE), "sendDocument", ["sendMessage", "sendDocument"]),
            (
                CompositeContent(parts=[TextContent(body="Here it is"), _PICTURE]),
                "sendPhoto",
                ["sendMessage", "sendPhoto"],
            ),
        ],
        ids=["split-text", "composite"],
    )
    async def test_a_retry_policy_never_sends_a_part_twice(
        self, sms_wire: SMSWire, content: EventContent, failing: str, methods: list[str]
    ) -> None:
        transport = _MethodTransport(errors={failing: 503})
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)
        kit = await _kit_sending_to(provider)

        sent = await kit.send_event("r1", "app", content, participant_id="u1")
        stored = await kit.store.get_event(sent.id)
        await kit.close()

        assert transport.methods == methods
        assert stored is not None
        failed = stored.delivery_results["telegram"]
        assert failed["status"] == "failed"
        assert failed["error"]["retryable"] is False
        assert failed["provider_message_id"] == "70"

    @pytest.mark.parametrize(
        "answer",
        [
            {"content": b"<html>captive portal</html>"},
            {"json": {"ok": True, "result": {"chat": {"id": 9}}}},
        ],
        ids=["html", "no-message-id"],
    )
    async def test_a_send_answered_unreadably_is_not_retried(
        self, sms_wire: SMSWire, answer: dict[str, Any]
    ) -> None:
        """A 2xx Telegram answered with no message the provider can read may
        have been delivered: final, so that a retry policy never sends it
        twice (RMK-2404); it was retried with each attempt."""
        sent: list[str] = []

        def handle(request: httpx2.Request) -> httpx2.Response:
            sent.append(request.url.path.rsplit("/", 1)[-1])
            return httpx2.Response(200, request=request, **answer)

        provider = sms_wire.scripted(TelegramBotProvider, _config(), httpx2.MockTransport(handle))
        kit = await _kit_sending_to(provider)

        event = await kit.send_event("r1", "app", TextContent(body="hi"), participant_id="u1")
        stored = await kit.store.get_event(event.id)
        await kit.close()

        assert sent == ["sendMessage"]
        assert stored is not None
        failed = stored.delivery_results["telegram"]
        assert failed["status"] == "failed"
        assert failed["error"]["retryable"] is False


def _form(request: httpx2.Request) -> dict[str, EmailMessage]:
    """The parts of a ``multipart/form-data`` request, by name, in order."""
    head = f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode()
    parsed = BytesParser(policy=email_policy).parsebytes(head + request.content)
    assert isinstance(parsed, EmailMessage)
    return {
        str(part.get_param("name", header="content-disposition")): part
        for part in parsed.iter_parts()
        if isinstance(part, EmailMessage)
    }


def _sent(transport: _MethodTransport) -> list[tuple[str, dict[str, Any]]]:
    """Each Bot API call *transport* answered: its method and its payload
    without the chat."""
    calls = []
    for method, request in zip(transport.methods, transport.requests, strict=True):
        payload = json.loads(request.content)
        assert payload.pop("chat_id") == "9"
        calls.append((method, payload))
    return calls


@requires_native
class TestTelegramComposites:
    """A composite goes out part by part, each as that part alone is sent, in
    order, as Discord and Messenger send it (RMK-2415)."""

    @pytest.mark.parametrize(
        ("parts", "calls"),
        [
            (
                [TextContent(body="Here it is"), _PICTURE],
                [("sendMessage", {"text": "Here it is"}), ("sendPhoto", {"photo": _PNG})],
            ),
            (
                [
                    MediaContent(url=_PNG, mime_type="image/png", caption="Look"),
                    LocationContent(latitude=45.5, longitude=-73.6),
                ],
                [
                    ("sendPhoto", {"photo": _PNG, "caption": "Look"}),
                    ("sendLocation", {"latitude": 45.5, "longitude": -73.6}),
                ],
            ),
            (
                [
                    RichContent(body="Pick", buttons=[{"text": "Yes", "callback_data": "y"}]),
                    MediaContent(url="https://cdn.example.com/a.pdf", mime_type="application/pdf"),
                ],
                [
                    (
                        "sendMessage",
                        {
                            "text": "Pick",
                            "reply_markup": {
                                "inline_keyboard": [[{"text": "Yes", "callback_data": "y"}]]
                            },
                        },
                    ),
                    ("sendDocument", {"document": "https://cdn.example.com/a.pdf"}),
                ],
            ),
            (
                [
                    CompositeContent(parts=[TextContent(body="Hello"), TextContent(body="")]),
                    VideoContent(url="https://cdn.example.com/a.mp4"),
                ],
                [
                    ("sendMessage", {"text": "Hello"}),
                    ("sendVideo", {"video": "https://cdn.example.com/a.mp4"}),
                ],
            ),
        ],
        ids=["text-and-picture", "captioned-picture-and-place", "buttons-and-document", "nested"],
    )
    async def test_a_composite_sends_its_parts_in_order(
        self, sms_wire: SMSWire, parts: list[EventContent], calls: list[tuple[str, dict[str, Any]]]
    ) -> None:
        """A text before a picture is a message of its own, never the
        picture's caption: a text takes 4096 characters, a caption 1024. The
        result names the first message, and lists every one."""
        transport = _MethodTransport()
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)

        result = await provider.send(_event(CompositeContent(parts=parts)), to="9")
        await provider.close()

        assert (result.success, result.provider_message_id) == (True, "70")
        assert result.metadata == {"sent_message_ids": [str(70 + n) for n in range(len(calls))]}
        assert _sent(transport) == calls

    @pytest.mark.parametrize(
        ("content", "error"),
        [
            (
                CompositeContent(parts=[TextContent(body=""), RichContent(body="")]),
                "empty_message",
            ),
            (MediaContent(url="app-media://photo-42", mime_type="image/png"), "invalid_media"),
            (
                CompositeContent(
                    parts=[
                        TextContent(body="Here it is"),
                        MediaContent(url="app-media://photo-43", mime_type="image/png"),
                    ]
                ),
                "invalid_media",
            ),
        ],
        ids=["nothing-to-send", "reference", "reference-after-a-text"],
    )
    async def test_a_send_it_cannot_make_is_refused_before_any_request(
        self, sms_wire: SMSWire, content: EventContent, error: str
    ) -> None:
        """Telegram fetches a media from an http(s) link, and is uploaded a
        ``data:`` URI's bytes: a reference (RFC §6.4) is refused before any
        message, where a composite sent the parts before it, then failed
        (RMK-2415)."""
        transport = _MethodTransport()
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)

        result = await provider.send(_event(content), to="9")
        await provider.close()

        assert (result.success, result.error, result.metadata) == (
            False,
            error,
            {"retryable": False},
        )
        assert transport.requests == []

    async def test_a_composite_with_a_picture_reaches_telegram_through_the_kit(
        self, sms_wire: SMSWire
    ) -> None:
        """Through the kit, as an integrator sends it: a text and a picture
        reach the chat as a message and a photo, and the delivery succeeds,
        where it failed with ``empty_message`` and sent nothing."""
        transport = _MethodTransport()
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)
        kit = await _kit_sending_to(provider)
        content = CompositeContent(parts=[TextContent(body="Here it is"), _PICTURE])

        sent = await kit.send_event("r1", "app", content, participant_id="u1")
        stored = await kit.store.get_event(sent.id)
        await kit.close()

        assert _kept_ids(stored) == ["70", "71"]
        assert _sent(transport) == [
            ("sendMessage", {"text": "Here it is"}),
            ("sendPhoto", {"photo": _PNG}),
        ]


_PNG_BYTES = b"\x89PNG\r\n\x1a\n"
_PDF_BYTES = b"%PDF-1.4"
_OGG_BYTES = b"OggS"
_MP4_BYTES = b"\x00\x00\x00\x18ftypmp42"


def _data_uri(media_type: str, data: bytes) -> str:
    return f"data:{media_type};base64,{base64.b64encode(data).decode()}"


@requires_native
class TestTelegramDataUris:
    """A ``data:`` URI is no link Telegram fetches: its bytes are uploaded
    with the message, as Messenger and Discord upload them (RMK-2432)."""

    @pytest.mark.parametrize(
        ("content", "method", "field", "said", "upload"),
        [
            (
                MediaContent(
                    url=_data_uri("image/png", _PNG_BYTES), mime_type="image/png", caption="Look"
                ),
                "sendPhoto",
                "photo",
                {"caption": "Look"},
                ("attachment.png", "image/png", _PNG_BYTES),
            ),
            (
                MediaContent(
                    url=_data_uri("application/pdf", _PDF_BYTES),
                    mime_type="application/pdf",
                    filename="report.pdf",
                ),
                "sendDocument",
                "document",
                {},
                ("report.pdf", "application/pdf", _PDF_BYTES),
            ),
            # A data: URI that names no type is uploaded as the media's.
            (
                MediaContent(url=_data_uri("", _PDF_BYTES), mime_type="application/pdf"),
                "sendDocument",
                "document",
                {},
                ("attachment.pdf", "application/pdf", _PDF_BYTES),
            ),
            (
                AudioContent(url=_data_uri("audio/ogg", _OGG_BYTES)),
                "sendAudio",
                "audio",
                {},
                ("attachment.ogg", "audio/ogg", _OGG_BYTES),
            ),
            (
                VideoContent(url=_data_uri("video/mp4", _MP4_BYTES)),
                "sendVideo",
                "video",
                {},
                ("attachment.mp4", "video/mp4", _MP4_BYTES),
            ),
        ],
        ids=["photo", "document", "untyped-document", "audio", "video"],
    )
    async def test_a_data_uri_is_uploaded_as_its_file(
        self,
        sms_wire: SMSWire,
        content: EventContent,
        method: str,
        field: str,
        said: dict[str, str],
        upload: tuple[str, str, bytes],
    ) -> None:
        """Through the kit, the media goes out by the method its kind calls
        for, as a link does, its bytes the file of that method's field
        (multipart), under the media's name or ``attachment.<subtype>``,
        typed as the URI says: the delivery succeeds, where it failed with
        ``invalid_media``."""
        transport = _MethodTransport()
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)
        kit = await _kit_sending_to(provider)

        sent = await kit.send_event("r1", "app", content, participant_id="u1")
        stored = await kit.store.get_event(sent.id)
        await kit.close()

        assert _kept_ids(stored) == ["70"]
        assert transport.methods == [method]
        form = _form(transport.requests[0])
        assert list(form) == ["chat_id", *said, field]
        assert {name: form[name].get_content() for name in ["chat_id", *said]} == {
            "chat_id": "9",
            **said,
        }
        file = form[field]
        assert (file.get_filename(), file.get_content_type(), file.get_content()) == upload

    async def test_a_composite_uploads_its_data_uri_picture_in_order(
        self, sms_wire: SMSWire
    ) -> None:
        transport = _MethodTransport()
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)
        kit = await _kit_sending_to(provider)
        picture = MediaContent(url=_data_uri("image/png", _PNG_BYTES), mime_type="image/png")
        content = CompositeContent(parts=[TextContent(body="Here it is"), picture])

        sent = await kit.send_event("r1", "app", content, participant_id="u1")
        stored = await kit.store.get_event(sent.id)
        await kit.close()

        assert _kept_ids(stored) == ["70", "71"]
        assert transport.methods == ["sendMessage", "sendPhoto"]
        assert json.loads(transport.requests[0].content) == {"chat_id": "9", "text": "Here it is"}
        form = _form(transport.requests[1])
        assert list(form) == ["chat_id", "photo"]
        file = form["photo"]
        assert (file.get_filename(), file.get_content_type(), file.get_content()) == (
            "attachment.png",
            "image/png",
            _PNG_BYTES,
        )

    @pytest.mark.parametrize(
        "content",
        [
            MediaContent(url="data:image/png;base64,@@", mime_type="image/png"),
            CompositeContent(
                parts=[
                    TextContent(body="Here it is"),
                    AudioContent(url="data:audio/ogg;base64,@@"),
                ]
            ),
            # A media type no form part's header can hold.
            MediaContent(url=_data_uri("image/png\x01", _PNG_BYTES), mime_type="image/png"),
        ],
        ids=["undecodable", "undecodable-after-a-text", "control-character"],
    )
    async def test_a_data_uri_it_cannot_upload_fails_before_any_request(
        self, sms_wire: SMSWire, content: EventContent
    ) -> None:
        """A ``data:`` URI that does not decode, or whose media type no form
        holds, fails the delivery with ``invalid_media``, final, before any
        message: a composite's parts before it unsent, nothing retried."""
        transport = _MethodTransport()
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)
        kit = await _kit_sending_to(provider)

        sent = await kit.send_event("r1", "app", content, participant_id="u1")
        stored = await kit.store.get_event(sent.id)
        await kit.close()

        assert stored is not None
        failed = stored.delivery_results["telegram"]
        assert failed["status"] == "failed"
        assert (failed["error"]["code"], failed["error"]["retryable"]) == ("invalid_media", False)
        assert transport.requests == []


@requires_native
class TestTelegramSignatureVerification:
    """Tests for TelegramBotProvider.verify_signature()."""

    def test_verify_valid_token(self, sms_wire: SMSWire) -> None:
        provider = sms_wire.provider(TelegramBotProvider, _config(webhook_secret="my-secret"))

        assert provider.verify_signature(b"ignored", "my-secret") is True

    def test_verify_invalid_token(self, sms_wire: SMSWire) -> None:
        provider = sms_wire.provider(TelegramBotProvider, _config(webhook_secret="my-secret"))

        assert provider.verify_signature(b"ignored", "wrong-token") is False

    def test_verify_no_webhook_secret(self, sms_wire: SMSWire) -> None:
        provider = sms_wire.provider(TelegramBotProvider, _config())

        with pytest.raises(ValueError, match="webhook_secret must be configured or registered"):
            provider.verify_signature(b"ignored", "any-token")

    async def test_explicit_registration_makes_the_secret_verifiable(
        self, sms_wire: SMSWire
    ) -> None:
        provider = sms_wire.scripted(
            TelegramBotProvider, _config(), _MockTransport({"ok": True, "result": True})
        )

        result = await provider.set_webhook("https://example.test/hook", secret="new-secret")

        assert result.success is True
        assert provider.verify_signature(b"ignored", "new-secret") is True

    async def test_successful_webhook_registration_updates_the_verified_secret(
        self, sms_wire: SMSWire
    ) -> None:
        provider = sms_wire.scripted(
            TelegramBotProvider,
            _config(webhook_secret="old-secret"),
            _MockTransport({"ok": True, "result": True}),
        )

        result = await provider.set_webhook("https://example.test/hook", secret="rotated-secret")

        assert result.success is True
        assert provider.verify_signature(b"ignored", "rotated-secret") is True
        assert provider.verify_signature(b"ignored", "old-secret") is False

    async def test_failed_webhook_registration_keeps_the_previous_verified_secret(
        self, sms_wire: SMSWire
    ) -> None:
        provider = sms_wire.scripted(
            TelegramBotProvider,
            _config(webhook_secret="old-secret"),
            _MockTransport(
                {"ok": False, "error_code": 400, "description": "Bad webhook"}, status=400
            ),
        )

        result = await provider.set_webhook("https://example.test/hook", secret="rejected-secret")

        assert result.success is False
        assert provider.verify_signature(b"ignored", "old-secret") is True
        assert provider.verify_signature(b"ignored", "rejected-secret") is False


@requires_native
class TestTelegramChanges:
    """An edit or a delete of a message the bot sent, by the ids Telegram
    gave it (RFC §6.6, Appendix A.13)."""

    @staticmethod
    def _bodies(transport: _MethodTransport, start: int = 0) -> list[tuple[str, dict[str, Any]]]:
        """Each JSON request from the *start*-th on: its method and body."""
        requests = list(zip(transport.methods, transport.requests, strict=True))
        return [(method, json.loads(request.content)) for method, request in requests[start:]]

    async def test_a_message_is_edited_then_deleted_by_its_telegram_id_through_the_kit(
        self,
        sms_wire: SMSWire,
    ) -> None:
        """As an integrator changes a message: the channel declares the
        changes its provider makes, the message's delivery keeps Telegram's
        id, and the edit and the delete name it."""
        transport = _MethodTransport()
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)
        kit = await _kit_sending_to(provider)

        hello = await kit.send_event("r1", "app", TextContent(body="Hello"), participant_id="u1")
        edit = EditContent(target_event_id=hello.id, new_content=TextContent(body="Hello, fixed"))
        await kit.send_event("r1", "app", edit, event_type=EventType.EDIT, participant_id="u1")
        delete = DeleteContent(target_event_id=hello.id)
        await kit.send_event("r1", "app", delete, event_type=EventType.DELETE, participant_id="u1")
        stored = await kit.store.get_event(hello.id)
        await kit.close()

        assert stored is not None
        assert stored.delivery_results["telegram"]["provider_message_id"] == "70"
        assert self._bodies(transport) == [
            ("sendMessage", {"chat_id": "9", "text": "Hello"}),
            ("editMessageText", {"chat_id": "9", "message_id": 70, "text": "Hello, fixed"}),
            ("deleteMessage", {"chat_id": "9", "message_id": 70}),
        ]

    async def test_a_message_sent_as_several_is_deleted_whole_and_edited_as_a_new_one(
        self,
        sms_wire: SMSWire,
    ) -> None:
        """A text went out as several messages, its code block as a file: a
        delete removes them all at once, an edit cannot rewrite them and
        reaches the chat as its text form, a new message."""
        transport = _MethodTransport()
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)
        kit = await _kit_sending_to(provider)

        long = await kit.send_event("r1", "app", TextContent(body=_CODE), participant_id="u1")
        parts = len(transport.requests)
        edit = EditContent(target_event_id=long.id, new_content=TextContent(body="Short"))
        await kit.send_event("r1", "app", edit, event_type=EventType.EDIT, participant_id="u1")
        delete = DeleteContent(target_event_id=long.id)
        await kit.send_event("r1", "app", delete, event_type=EventType.DELETE, participant_id="u1")
        await kit.close()

        assert parts > 1
        assert self._bodies(transport, parts) == [
            ("sendMessage", {"chat_id": "9", "text": "Correction: Short"}),
            ("deleteMessages", {"chat_id": "9", "message_ids": list(range(70, 70 + parts))}),
        ]

    async def test_a_delete_of_more_than_a_hundred_messages_takes_one_call_per_hundred(
        self,
        sms_wire: SMSWire,
    ) -> None:
        transport = _MethodTransport()
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)
        ids = [str(n) for n in range(1, 102)]
        delete = DeleteContent(target_event_id="e1", target_provider_message_ids=ids)

        result = await provider.send(_event(delete), to="9")
        await provider.close()

        assert (result.success, result.provider_message_id) == (True, "1")
        assert [body["message_ids"] for _, body in self._bodies(transport)] == [
            list(range(1, 101)),
            [101],
        ]

    @pytest.mark.parametrize(
        ("change", "answer"),
        [
            (EditContent(target_event_id="e1", new_content=TextContent(body="Hi")), _NOT_MODIFIED),
            (DeleteContent(target_event_id="e1"), _NOT_FOUND),
        ],
        ids=["an-edit-not-modified", "a-delete-not-found"],
    )
    async def test_a_change_retried_after_a_timeout_that_telegram_says_is_made_succeeds(
        self, sms_wire: SMSWire, change: EditContent | DeleteContent, answer: str
    ) -> None:
        """HITL 27ccc950: a change whose try timed out may have been made;
        its retry then meets Telegram's answer to a change already made,
        which is its success."""
        transport = _ScriptedTransport(_timed_out, _telegram_says(answer))
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)
        event = _event(change.model_copy(update={"target_provider_message_ids": ["70"]}))

        first = await provider.send(event, to="9")
        retried = await provider.send(event, to="9")
        await provider.close()

        assert (first.success, first.error) == (False, "timeout")
        assert (retried.success, retried.provider_message_id, retried.error) == (True, "70", None)

    @pytest.mark.parametrize("answer", [_NOT_MODIFIED, _NOT_FOUND], ids=["edit", "delete"])
    async def test_a_timeout_to_one_chat_makes_no_retry_to_another(
        self, sms_wire: SMSWire, answer: str
    ) -> None:
        """One provider sends the same change to two chats (two channels
        sharing it): chat 9's try times out, and chat 10's first try, which
        retries nothing, meets Telegram's answer to a change already made: it
        is the refusal it says. Chat 9's retry still reads it as made."""
        change: EditContent | DeleteContent = (
            EditContent(target_event_id="e1", new_content=TextContent(body="Hi"))
            if answer == _NOT_MODIFIED
            else DeleteContent(target_event_id="e1")
        )
        transport = _ScriptedTransport(_timed_out, _telegram_says(answer), _telegram_says(answer))
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)
        event = _event(change.model_copy(update={"target_provider_message_ids": ["70"]}))

        await provider.send(event, to="9")
        other_chat = await provider.send(event, to="10")
        retried = await provider.send(event, to="9")
        await provider.close()

        assert (other_chat.success, other_chat.error) == (False, "telegram_400")
        assert (retried.success, retried.provider_message_id) == (True, "70")

    @pytest.mark.parametrize(
        "before",
        [None, _unavailable, _telegram_says(_NOT_MODIFIED)],
        ids=["no-try-before", "a-refusal-before", "the-answer-before"],
    )
    @pytest.mark.parametrize("answer", [_NOT_MODIFIED, _NOT_FOUND], ids=["edit", "delete"])
    async def test_that_answer_without_a_timeout_before_is_a_refusal(
        self,
        sms_wire: SMSWire,
        before: Callable[[httpx2.Request], httpx2.Response] | None,
        answer: str,
    ) -> None:
        """Only a retry after a timeout reads Telegram's answer as a change
        already made: otherwise it is the refusal it says."""
        change: EditContent | DeleteContent = (
            EditContent(target_event_id="e1", new_content=TextContent(body="Hi"))
            if answer == _NOT_MODIFIED
            else DeleteContent(target_event_id="e1")
        )
        tries = [before, _telegram_says(answer)] if before else [_telegram_says(answer)]
        transport = _ScriptedTransport(*tries)
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)
        event = _event(change.model_copy(update={"target_provider_message_ids": ["70"]}))

        for _ in tries:
            result = await provider.send(event, to="9")
        await provider.close()

        assert (result.success, result.error) == (False, "telegram_400")
        assert result.metadata["description"] == answer

    async def test_an_edit_whose_try_timed_out_is_made_once_through_the_kit(
        self, sms_wire: SMSWire
    ) -> None:
        """End to end: the kit retries the edit whose try timed out, Telegram
        answers that the message already holds its text, and the edit's
        delivery succeeds: nothing is recorded as failed."""
        transport = _ScriptedTransport(_sent_70, _timed_out, _telegram_says(_NOT_MODIFIED))
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)
        kit = await _kit_sending_to(provider)

        hello = await kit.send_event("r1", "app", TextContent(body="Hello"), participant_id="u1")
        edit = EditContent(target_event_id=hello.id, new_content=TextContent(body="Hello, fixed"))
        edited = await kit.send_event(
            "r1", "app", edit, event_type=EventType.EDIT, participant_id="u1"
        )
        stored = await kit.store.get_event(edited.id)
        await kit.close()

        assert [request.url.path.rsplit("/", 1)[-1] for request in transport.requests] == [
            "sendMessage",
            "editMessageText",
            "editMessageText",
        ]
        assert stored is not None and stored.delivery_results == {}

    @pytest.mark.parametrize(
        "change",
        [
            EditContent(target_event_id="e1", new_content=TextContent(body="Hi")),
            EditContent(
                target_event_id="e1",
                new_content=TextContent(body="Hi"),
                target_provider_message_ids=["70", "71"],
            ),
            EditContent(
                target_event_id="e1",
                new_content=_PICTURE,
                target_provider_message_ids=["70"],
            ),
            *[
                EditContent(
                    target_event_id="e1", new_content=item, target_provider_message_ids=["70"]
                )
                for item in (
                    SystemContent(body="status", data={"app": object()}),
                    TemplateContent(template_id="a", body="notice"),
                    ToolCallContent(tool_id="t", tool_name="lookup"),
                )
            ],
            DeleteContent(target_event_id="e1"),
            DeleteContent(target_event_id="e1", target_provider_message_ids=[]),
        ],
        ids=[
            "edit-of-no-id",
            "edit-of-two",
            "edit-to-a-picture",
            "system",
            "template",
            "tool",
            "delete-of-no-id",
            "no-ids",
        ],
    )
    async def test_a_change_it_cannot_make_is_refused_final_before_any_request(
        self, sms_wire: SMSWire, change: EditContent | DeleteContent
    ) -> None:
        transport = _MethodTransport()
        provider = sms_wire.scripted(TelegramBotProvider, _config(), transport)

        result = await provider.send(_event(change), to="9")
        await provider.close()

        assert (result.success, result.error, result.metadata) == (
            False,
            "unsupported_change",
            {"retryable": False},
        )
        assert transport.requests == []


@requires_native
async def test_media_size_is_local_only(sms_wire: SMSWire) -> None:
    sms_wire.reply({"ok": True, "result": {"message_id": 7}})
    provider = sms_wire.provider(TelegramBotProvider, _config())
    media = MediaContent(url=_PNG, mime_type="image/png", size_bytes=2**64)
    result = await provider.send(_event(media), "9")
    assert result.success
    assert json.loads(sms_wire.requests[0].content)["photo"] == _PNG
    assert media.size_bytes == 2**64
