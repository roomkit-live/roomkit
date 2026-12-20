"""The SDK keeps its SMS imports and defers delivery to roomkit-providers."""

from __future__ import annotations

import asyncio
import sys
from importlib import import_module
from types import ModuleType
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import CompositeContent, SystemContent, ToolCallContent
from roomkit.providers.sms import SMSProvider, extract_sms_meta
from tests.conftest import make_event
from tests.environment_proxies import set_proxy_environment
from tests.test_providers.sms_wire import SMSWire, requires_sms

_VENDORS = {
    "Twilio": {"account_sid": "AC1", "auth_token": "private"},
    "Telnyx": {"api_key": "private"},
    "Sinch": {"service_plan_id": "sp", "api_token": "private"},
    "VoiceMeUp": {"username": "user", "auth_token": "private"},
}
_NUMBER = "+15550000001"


@pytest.mark.parametrize("vendor", _VENDORS)
def test_config_without_native_package(vendor: str, monkeypatch: pytest.MonkeyPatch) -> None:
    module = import_module(f"roomkit.providers.{vendor.lower()}")
    monkeypatch.setitem(sys.modules, "roomkit_providers", None)
    monkeypatch.setitem(sys.modules, f"roomkit_providers.sms.{vendor.lower()}", None)
    config = getattr(module, vendor + "Config")(from_number=_NUMBER, **_VENDORS[vendor])
    with pytest.raises(ImportError, match="pip install 'roomkit-providers>=0.2.0'") as error:
        getattr(module, vendor + "SMSProvider")(config)
    assert "private" not in str(error.value)


@pytest.mark.parametrize("vendor", _VENDORS)
async def test_delivery_and_cleanup(vendor: str, monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = import_module(f"roomkit.providers.{vendor.lower()}")
    binding = ModuleType(f"roomkit_providers.sms.{vendor.lower()}")
    native = AsyncMock(spec=SMSProvider)
    native.from_number = _NUMBER
    native.send.return_value = ProviderResult(success=True, provider_message_id="id")
    build = Mock(return_value=native)
    config_type = getattr(sdk, vendor + "Config")
    monkeypatch.setattr(binding, vendor + "SMS", build, raising=False)
    monkeypatch.setattr(binding, vendor + "Config", config_type, raising=False)
    monkeypatch.setitem(sys.modules, binding.__name__, binding)

    class CustomConfig(config_type):
        extra: str = "local-only"

    config = CustomConfig(from_number=_NUMBER, timeout=7, connect_timeout=2, **_VENDORS[vendor])
    options = {"public_key": "key"} if vendor == "Telnyx" else {}
    provider = getattr(sdk, vendor + "SMSProvider")(config, **options)
    build.assert_called_once_with(config_type(**config.model_dump(exclude={"extra"})), **options)
    assert isinstance(provider, SMSProvider)
    assert provider.name == vendor + "SMSProvider"
    assert provider.from_number == _NUMBER
    telemetry = Mock()
    provider._telemetry = telemetry
    marker = object()
    event = make_event(participant_id="", metadata={"trace": marker})
    event.content = CompositeContent(
        parts=[
            SystemContent(body="Hello", data={"raw": b"\\xff"}),
            ToolCallContent(tool_name="tool", tool_id="id", result=marker),
        ]
    )
    try:
        result = await provider.send(event, _NUMBER, "+15550000002")
        assert result is native.send.return_value
        native.send.assert_awaited_once()
        message, to, sender = native.send.await_args.args
        assert (to, sender) == (_NUMBER, "+15550000002")
        assert message.id == event.id
        assert "Hello" in message.model_dump_json()
        assert event.metadata["trace"] is marker
        assert native._telemetry is telemetry
    finally:
        await provider.close()
    native.close.assert_awaited_once_with()


def _local_provider(vendor: str, url: str, timeout: float = 3) -> SMSProvider:
    sdk = import_module(f"roomkit.providers.{vendor.lower()}")
    config = getattr(sdk, vendor + "Config")(
        from_number=_NUMBER, api_base_url=url, timeout=timeout, **_VENDORS[vendor]
    )
    return getattr(sdk, vendor + "SMSProvider")(config)


@requires_sms
@pytest.mark.parametrize("vendor", _VENDORS)
@pytest.mark.parametrize(
    ("status", "retryable"), [(400, False), (403, False), (429, True), (503, True)]
)
async def test_native_refusals(
    vendor: str, status: int, retryable: bool, sms_wire: SMSWire
) -> None:
    sms_wire.reply({}, status_code=status)
    provider = _local_provider(vendor, sms_wire.url)
    try:
        result = await provider.send(make_event(body="hello"), _NUMBER)
    finally:
        await provider.close()
    assert not result.success
    assert result.metadata["retryable"] is retryable
    assert len(sms_wire.requests) == 1


@requires_sms
@pytest.mark.parametrize("vendor", _VENDORS)
async def test_empty_message_never_reaches_the_vendor(vendor: str, sms_wire: SMSWire) -> None:
    sms_wire.reply({})
    provider = _local_provider(vendor, sms_wire.url)
    try:
        result = await provider.send(make_event(body=""), _NUMBER)
    finally:
        await provider.close()
    assert (result.success, result.error, result.metadata) == (
        False,
        "empty_message",
        {"retryable": False},
    )
    assert not sms_wire.requests


@requires_sms
@pytest.mark.parametrize("vendor", _VENDORS)
@pytest.mark.parametrize("failure", ["disconnect", "timeout", "refused"])
async def test_failed_transport_returns_a_result(
    vendor: str, failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_proxy_environment(monkeypatch)

    async def fail(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await reader.readuntil(b"\r\n\r\n")
            if failure == "timeout":
                await reader.read()
        finally:
            writer.close()
            await writer.wait_closed()

    async with await asyncio.start_server(fail, "127.0.0.1", 0) as server:
        url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        if failure == "refused":
            server.close()
        provider = _local_provider(vendor, url, timeout=0.1 if failure == "timeout" else 2)
        try:
            async with asyncio.timeout(5):
                result = await provider.send(make_event(body="hello"), _NUMBER)
        finally:
            await provider.close()
    assert not result.success
    assert result.error
    assert (result.error == "timeout") == (failure == "timeout")


@requires_sms
@pytest.mark.parametrize(
    ("vendor", "stamp"),
    [
        ("voicemeup", "2026-01-28T13:00:14"),
        ("sinch", "2026-01-28T13:00:14-05:00"),
        ("telnyx", "2026-01-28T13:00:14+01:00"),
    ],
)
def test_original_timestamp(vendor: str, stamp: str) -> None:
    payload: dict[str, Any] = {
        "voicemeup": {"datetime_transmission": stamp.replace("T", " "), "message": "Hello"},
        "sinch": {"received_at": stamp, "body": "Hello"},
        "telnyx": {
            "data": {
                "event_type": "message.received",
                "payload": {
                    "received_at": stamp,
                    "text": "Hello",
                },
            }
        },
    }[vendor]
    meta = extract_sms_meta(vendor, payload)
    assert meta.timestamp is not None and meta.timestamp.isoformat() == stamp
    assert meta.to_inbound("sms").metadata["timestamp"] == stamp
