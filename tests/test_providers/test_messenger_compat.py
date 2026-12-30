"""The SDK exposes Messenger without eagerly loading its native implementation."""

from __future__ import annotations

import asyncio
import hmac
import sys
from types import ModuleType
from unittest.mock import AsyncMock, Mock

import pytest

from roomkit.models.delivery import ProviderResult
from roomkit.providers.messenger import (
    FacebookMessengerProvider,
    MessengerConfig,
    MessengerProvider,
    parse_messenger_webhook,
)
from tests.conftest import make_event
from tests.environment_proxies import set_proxy_environment
from tests.test_providers.sms_wire import SMSWire, failed_endpoint, requires_sms


def test_optional_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "roomkit_providers", None)
    monkeypatch.setitem(sys.modules, "roomkit_providers.messenger.facebook", None)
    config = MessengerConfig(page_access_token="private")
    assert config.base_url.endswith("/v21.0/me/messages")
    with pytest.raises(ImportError, match="roomkit-providers>=0.32.0") as error:
        FacebookMessengerProvider(config)
    assert "private" not in str(error.value)
    with pytest.raises(ImportError, match="roomkit-providers"):
        parse_messenger_webhook({}, "fb")


async def test_messenger_delegates(monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("roomkit_providers.messenger.facebook")
    native = AsyncMock(spec=MessengerProvider)
    native.send.return_value = ProviderResult(success=True, provider_message_id="mid")
    build = Mock(return_value=native)
    monkeypatch.setattr(module, "MessengerConfig", MessengerConfig, raising=False)
    monkeypatch.setattr(module, "FacebookMessenger", build, raising=False)
    monkeypatch.setitem(sys.modules, module.__name__, module)

    class CustomConfig(MessengerConfig):
        local: str = "application data"

    config = CustomConfig(
        page_access_token="private",
        app_secret="secret",
        api_version="v25.0",
        api_base_url="http://127.0.0.1:1",
        timeout=7,
        connect_timeout=2,
    )
    provider = FacebookMessengerProvider(config)
    try:
        build.assert_called_once_with(MessengerConfig(**config.model_dump(exclude={"local"})))
        assert provider.name == "FacebookMessengerProvider"
        assert isinstance(provider, MessengerProvider)
        native.verify_signature.return_value = True
        assert provider.verify_signature(b"body", "signature")
        native.verify_signature.assert_called_once_with(b"body", "signature")
        telemetry = Mock()
        provider._telemetry = telemetry
        event = make_event(body="hello", metadata={"local": object()})
        result = await provider.send(event, "psid")
        assert result is native.send.return_value
        (sent, recipient), kwargs = native.send.await_args
        assert not kwargs and recipient == "psid"
        assert sent.metadata == {} and sent.content == event.content
        assert event.metadata.keys() == {"local"}
        assert native._telemetry is telemetry
    finally:
        await provider.close()
    await provider.close()
    native.close.assert_awaited_once_with()


@requires_sms
@pytest.mark.parametrize("failure", ["disconnect", "timeout", "refused"])
async def test_transport_errors(failure: str, monkeypatch: pytest.MonkeyPatch) -> None:
    set_proxy_environment(monkeypatch)
    async with failed_endpoint(failure) as url:
        config = MessengerConfig(
            page_access_token="private",
            api_base_url=url,
            timeout=0.1 if failure == "timeout" else 2,
        )
        provider = FacebookMessengerProvider(config)
        try:
            async with asyncio.timeout(5):
                result = await provider.send(make_event(body="hello"), "psid")
        finally:
            await provider.close()
        assert not result.success and result.error
        assert (result.error == "timeout") == (failure == "timeout")


@requires_sms
async def test_empty_message_stays_local(sms_wire: SMSWire) -> None:
    provider = sms_wire.provider(FacebookMessengerProvider, MessengerConfig(page_access_token="t"))
    result = await provider.send(make_event(body=""), "psid")
    assert (result.success, result.error, result.metadata) == (
        False,
        "empty_message",
        {"retryable": False},
    )
    assert not sms_wire.requests


@requires_sms
async def test_graph_errors_do_not_repeat_the_token(sms_wire: SMSWire) -> None:
    token = "fake-page-token"
    sms_wire.reply({"error": {"code": 190, "message": f"Token {token} has expired"}}, 401)
    provider = sms_wire.provider(
        FacebookMessengerProvider, MessengerConfig(page_access_token=token)
    )
    result = await provider.send(make_event(body="hello"), "psid")
    assert not result.success
    assert token not in result.model_dump_json()
    assert not result.metadata["retryable"]


@requires_sms
async def test_close_stops_delivery_but_keeps_signature_checks(sms_wire: SMSWire) -> None:
    sms_wire.reply({"message_id": "should-not-be-sent"})
    provider = sms_wire.provider(
        FacebookMessengerProvider, MessengerConfig(page_access_token="t", app_secret="secret")
    )
    await provider.close()
    await provider.close()
    signature = "sha256=" + hmac.digest(b"secret", b"{}", "sha256").hex()
    assert provider.verify_signature(b"{}", signature)
    with pytest.raises(RuntimeError, match="closed"):
        await provider.send(make_event(body="hello"), "psid")
    assert not sms_wire.requests
