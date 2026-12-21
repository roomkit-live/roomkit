"""Public Telegram imports, optional native delivery and per-update data."""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import AsyncMock, Mock

import pytest

from roomkit.models.delivery import ProviderResult
from roomkit.providers.telegram import (
    MockTelegramProvider,
    TelegramBotAPI,
    TelegramBotProvider,
    TelegramCallback,
    TelegramConfig,
    TelegramMessageParts,
    TelegramProvider,
    TelegramUpdate,
    parse_telegram_message,
    parse_telegram_update,
    parse_telegram_webhook,
)
from tests.conftest import make_event
from tests.environment_proxies import set_proxy_environment
from tests.test_providers.sms_wire import SMSWire, failed_endpoint
from tests.test_providers.sms_wire import requires_sms as requires_native


def test_optional_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "roomkit_providers", None)
    monkeypatch.setitem(sys.modules, "roomkit_providers.telegram.botapi", None)
    config = TelegramConfig(bot_token="private")
    assert isinstance(MockTelegramProvider(), TelegramProvider)
    for client in (TelegramBotProvider, TelegramBotAPI):
        with pytest.raises(ImportError, match="roomkit-providers>=0.6.0") as error:
            client(config)
        assert "private" not in str(error.value)
    with pytest.raises(ImportError, match="roomkit-providers"):
        parse_telegram_webhook({}, "tg")


async def test_delegate_preserves_telemetry_and_ignores_application_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = ModuleType("roomkit_providers.telegram.botapi")
    native = AsyncMock(spec=TelegramProvider)
    native.send.return_value = ProviderResult(success=True, provider_message_id="7")
    build = Mock(return_value=native)
    monkeypatch.setattr(module, "TelegramConfig", TelegramConfig, raising=False)
    monkeypatch.setattr(module, "TelegramBot", build, raising=False)
    monkeypatch.setitem(sys.modules, module.__name__, module)

    class CustomConfig(TelegramConfig):
        local: str = "ignored"

    provider = TelegramBotProvider(CustomConfig(bot_token="t"))
    build.assert_called_once_with(TelegramConfig(bot_token="t"))
    telemetry = Mock()
    provider._telemetry = telemetry
    event = make_event(body="hello", metadata={"local": object()})
    result = await provider.send(event, "123")
    (sent, recipient), _ = native.send.await_args
    assert result is native.send.return_value and recipient == "123"
    assert sent.metadata == {} and sent.content == event.content and sent.id == event.id
    assert event.metadata.keys() == {"local"}
    assert native._telemetry is telemetry
    await provider.close()
    await provider.close()
    native.close.assert_awaited_once_with()


@requires_native
def test_readers_use_sdk_types_and_preserve_large_audit_fields() -> None:
    number = 123456789012345678901
    entity = {"type": "bold", "offset": 0, "length": 2, "extra": number}
    msg = {
        "message_id": 5,
        "chat": {"id": 12},
        "from": {"id": 11},
        "date": number,
        "voice": {"file_id": "abc", "file_size": number},
        "caption": "hi",
        "caption_entities": [None, entity],
    }
    payload = {"message": msg, "update_id": number}
    (inbound,) = parse_telegram_webhook(payload, "tg")
    parts = parse_telegram_message(msg)
    edited = parse_telegram_update({"edited_message": msg})
    press = parse_telegram_update({"callback_query": {"id": "abc", "data": "ok"}})
    assert isinstance(parts, TelegramMessageParts)
    assert isinstance(edited, TelegramUpdate) and edited.edited
    assert press and isinstance(press.callback, TelegramCallback)
    assert inbound.raw_payload == payload and inbound.metadata["date"] == number
    assert edited.message == msg
    assert parts.metadata["file_size"] == number
    entity["extra"] = 0
    assert parts.entities[0]["extra"] == number
    assert inbound.raw_payload["message"]["caption_entities"][1]["extra"] == number
    assert edited.message["caption_entities"][1]["extra"] == number


@requires_native
async def test_close_stops_requests_and_retains_last_accepted_secret(
    sms_wire: SMSWire, monkeypatch: pytest.MonkeyPatch
) -> None:
    sms_wire.reply({"ok": True, "result": True})
    provider = sms_wire.provider(
        TelegramBotProvider, TelegramConfig(bot_token="t", webhook_secret="old")
    )
    assert (await provider.set_webhook("https://example.com/in", secret="new")).success
    await provider.close()
    monkeypatch.setenv("HTTPS_PROXY", "http://invalid:bad-port")
    assert provider.verify_signature(b"{}", "new")
    assert not provider.verify_signature(b"{}", "old")
    with pytest.raises(RuntimeError, match="closed"):
        await provider.send(make_event(body="hi"), "12")
    with pytest.raises(RuntimeError, match="closed"):
        await provider.get_me()
    assert len(sms_wire.requests) == 1


@requires_native
@pytest.mark.parametrize(
    ("failure", "error"),
    [("disconnect", "RemoteProtocolError"), ("timeout", "timeout"), ("refused", "ConnectError")],
)
async def test_transport_failure_hides_token(
    failure: str, error: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_proxy_environment(monkeypatch)
    async with failed_endpoint(failure) as url:
        provider = TelegramBotProvider(
            TelegramConfig(
                bot_token="private", api_base_url=url, timeout=0.2 if failure == "timeout" else 2
            )
        )
        try:
            result = await provider.send(make_event(body="hello"), "123")
            assert not result.success and result.error == error
            assert "private" not in str(result)
            assert await provider.get_file("file-1") is None
            assert await provider.download_file("photos/file_1.jpg") is None
        finally:
            await provider.close()


@requires_native
@pytest.mark.parametrize(
    ("status", "retryable"), [(400, False), (403, False), (429, True), (503, True)]
)
async def test_retry_decision(sms_wire: SMSWire, status: int, retryable: bool) -> None:
    sms_wire.reply({}, status)
    provider = sms_wire.provider(TelegramBotProvider, TelegramConfig(bot_token="t"))
    result = await provider.send(make_event(body="hello"), "123")
    assert not result.success and result.metadata["retryable"] is retryable


@requires_native
async def test_empty_message_is_final_without_delivery(sms_wire: SMSWire) -> None:
    sms_wire.reply({"ok": True})
    provider = sms_wire.provider(TelegramBotProvider, TelegramConfig(bot_token="t"))
    result = await provider.send(make_event(body=""), "123")
    assert (result.success, result.error, result.metadata) == (
        False,
        "empty_message",
        {"retryable": False},
    )
    assert not sms_wire.requests


@pytest.mark.parametrize("payload", [None, [], True, "update", 1])
def test_webhook_ignores_non_object_json(payload: object) -> None:
    assert parse_telegram_webhook(payload, "tg") == []  # type: ignore[arg-type]
