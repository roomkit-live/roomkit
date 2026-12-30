"""RCS SDK compatibility with optional native providers."""

from __future__ import annotations

import asyncio
import sys
from importlib import import_module
from types import ModuleType
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs

import pytest

from roomkit.models.event import MediaContent
from roomkit.providers.rcs import RCSDeliveryResult, RCSProvider
from roomkit.providers.twilio import TwilioRCSConfig, TwilioRCSProvider
from tests.conftest import make_event
from tests.environment_proxies import set_proxy_environment
from tests.test_providers.sms_wire import SMSWire, failed_endpoint, requires_sms

_VENDORS = {
    "Twilio": {"account_sid": "AC1", "auth_token": "private", "messaging_service_sid": "MG1"},
    "Telnyx": {"api_key": "private", "agent_id": "agent"},
}
_NUMBER = "+15145550101"


@pytest.mark.parametrize("vendor", _VENDORS)
def test_package_is_optional_until_use(vendor: str, monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = import_module(f"roomkit.providers.{vendor.lower()}")
    monkeypatch.setitem(sys.modules, "roomkit_providers", None)
    monkeypatch.setitem(sys.modules, f"roomkit_providers.rcs.{vendor.lower()}", None)
    config = getattr(sdk, vendor + "RCSConfig")(**_VENDORS[vendor])
    with pytest.raises(ImportError, match="pip install 'roomkit-providers>=0.32.0'") as err:
        getattr(sdk, vendor + "RCSProvider")(config)
    assert "private" not in str(err.value)
    with pytest.raises(ImportError, match="roomkit-providers"):
        getattr(sdk, f"parse_{vendor.lower()}_rcs_webhook")({}, "rcs")


@pytest.mark.parametrize("vendor", _VENDORS)
async def test_delegate_preserves_delivery_contract(
    vendor: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sdk = import_module(f"roomkit.providers.{vendor.lower()}")
    binding = ModuleType(f"roomkit_providers.rcs.{vendor.lower()}")
    config_type = getattr(sdk, vendor + "RCSConfig")
    native = AsyncMock(spec=RCSProvider)
    native.sender_id = "configured"
    native.send.return_value = RCSDeliveryResult(success=True, provider_message_id="msg")
    build = Mock(return_value=native)
    monkeypatch.setattr(binding, vendor + "RCSConfig", config_type, raising=False)
    monkeypatch.setattr(binding, vendor + "RCS", build, raising=False)
    monkeypatch.setitem(sys.modules, binding.__name__, binding)

    class CustomConfig(config_type):
        private_setting: str = "local-only"

    config = CustomConfig(timeout=7, connect_timeout=2, **_VENDORS[vendor])
    options = {"public_key": "key"} if vendor == "Telnyx" else {}
    provider = getattr(sdk, vendor + "RCSProvider")(config, **options)
    try:
        build.assert_called_once_with(
            config_type(**config.model_dump(exclude={"private_setting"})), **options
        )
        assert isinstance(provider, RCSProvider)
        assert provider.name == vendor + "RCSProvider"
        assert provider.sender_id == "configured"
        kwargs = (
            {"url": "https://example.com/rcs"} if vendor == "Twilio" else {"tolerance_seconds": 60}
        )
        native.verify_signature.return_value = True
        assert provider.verify_signature(b"body", "signature", "stamp", **kwargs)
        native.verify_signature.assert_called_once_with(b"body", "signature", "stamp", **kwargs)
        event = make_event(body="hello", metadata={"local": object()})
        result = await provider.send(event, _NUMBER, fallback=False)
        assert result is native.send.return_value
        (sent, recipient), options = native.send.await_args
        assert recipient == _NUMBER and options == {"fallback": False}
        assert sent.content == event.content and sent.metadata == {}
        assert event.metadata.keys() == {"local"}
    finally:
        await provider.close()
    native.close.assert_awaited_once_with()


def _local_provider(vendor: str, url: str, timeout: float = 3) -> RCSProvider:
    sdk = import_module(f"roomkit.providers.{vendor.lower()}")
    config = getattr(sdk, vendor + "RCSConfig")(
        api_base_url=url, timeout=timeout, **_VENDORS[vendor]
    )
    return getattr(sdk, vendor + "RCSProvider")(config)


@requires_sms
@pytest.mark.parametrize("fallback", [True, False])
async def test_twilio_delivery(sms_wire: SMSWire, fallback: bool) -> None:
    provider = sms_wire.provider(TwilioRCSProvider, TwilioRCSConfig(**_VENDORS["Twilio"]))
    telemetry = Mock()
    provider._telemetry = telemetry
    sms_wire.reply({"sid": "SM1", "channel": "sms"})
    event = make_event(body="café", metadata={"local": object()})
    result = await provider.send(event, _NUMBER, fallback=fallback)
    assert result.success and result.provider_message_id == "SM1"
    assert result.channel_used == "rcs" and not result.fallback
    [request] = sms_wire.requests
    assert request.method == "POST"
    assert request.url.path == "/2010-04-01/Accounts/AC1/Messages.json"
    assert parse_qs(request.content.decode()) == {
        "MessagingServiceSid": ["MG1"],
        "Body": ["café"],
        "To": [_NUMBER if fallback else "rcs:" + _NUMBER],
    }
    metric = telemetry.record_metric.call_args
    assert metric.args[0] == "roomkit.delivery.send_ms"
    assert metric.kwargs == {"unit": "ms", "attributes": {"provider": "TwilioRCSProvider"}}
    with pytest.raises(NotImplementedError):
        await provider.check_capability(_NUMBER)
    assert len(sms_wire.requests) == 1


@requires_sms
async def test_twilio_media(sms_wire: SMSWire) -> None:
    provider = sms_wire.provider(TwilioRCSProvider, TwilioRCSConfig(**_VENDORS["Twilio"]))
    sms_wire.reply({"sid": "SM1"})
    image = MediaContent(url="https://example.com/a.jpg", mime_type="image/jpeg")
    event = make_event().model_copy(update={"content": image})
    assert (await provider.send(event, _NUMBER)).success
    assert parse_qs(sms_wire.requests[0].content.decode())["MediaUrl0"] == [image.url]


@requires_sms
@pytest.mark.parametrize(
    ("status", "retryable"), [(400, False), (403, False), (429, True), (503, True)]
)
async def test_twilio_refusals(sms_wire: SMSWire, status: int, retryable: bool) -> None:
    provider = sms_wire.provider(TwilioRCSProvider, TwilioRCSConfig(**_VENDORS["Twilio"]))
    sms_wire.reply({"code": 21211, "message": "bad number"}, status)
    result = await provider.send(make_event(body="hi"), _NUMBER)
    assert not result.success and result.metadata["retryable"] is retryable
    if status == 400:
        assert result.error == "twilio_21211"
        assert result.metadata["message"] == "bad number"


@requires_sms
@pytest.mark.parametrize("vendor", _VENDORS)
async def test_empty_message_stays_local(sms_wire: SMSWire, vendor: str) -> None:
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
async def test_failed_transport(
    vendor: str, failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_proxy_environment(monkeypatch)
    async with failed_endpoint(failure) as url:
        provider = _local_provider(vendor, url, timeout=0.1 if failure == "timeout" else 2)
        try:
            async with asyncio.timeout(5):
                result = await provider.send(make_event(body="hello"), _NUMBER)
                if vendor == "Telnyx":
                    assert await provider.check_capability(_NUMBER) is False
        finally:
            await provider.close()
    assert not result.success and result.error
    assert (result.error == "timeout") == (failure == "timeout")
