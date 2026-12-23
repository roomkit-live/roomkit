"""Public source and delivery imports share one native transport per account."""

from __future__ import annotations

import secrets
from pathlib import Path

import pytest
from roomkit_providers.buzz import relay
from roomkit_providers.whatsapp import personal

from roomkit.channels import WhatsAppPersonalChannel
from roomkit.models import ChannelType, EventSource, RoomEvent, TextContent
from roomkit.providers.buzz import BuzzConfig, BuzzProvider
from roomkit.providers.whatsapp import WhatsAppPersonalProvider
from roomkit.sources import BuzzRelaySource, WhatsAppPersonalSourceProvider


async def test_sdk_buzz_identity_builds_one_native_source_and_provider() -> None:
    config = BuzzConfig(relay_url="ws://127.0.0.1:1", private_key=secrets.token_hex(32))
    source = BuzzRelaySource(config, relay_channel_id="channel")
    assert isinstance(source, relay.BuzzRelay)
    assert not hasattr(source, "client")
    provider = BuzzProvider(source)
    assert isinstance(provider, relay.Buzz)
    assert provider.name == "buzz"
    await provider.close()


async def test_whatsapp_imports_share_the_link_and_report_text_capabilities(
    tmp_path: Path,
) -> None:
    device = personal.WhatsAppDevice(tmp_path)
    source = WhatsAppPersonalSourceProvider(device, "wa", live_only=True)
    assert isinstance(source, personal.WhatsAppPersonalSourceProvider)
    provider = WhatsAppPersonalProvider(source)
    assert isinstance(provider, personal.WhatsAppPersonalProvider)
    channel = WhatsAppPersonalChannel("wa", provider=provider)
    assert channel.capabilities() == provider.channel().capabilities()
    event = RoomEvent(
        room_id="room",
        source=EventSource(channel_id="wa", channel_type=ChannelType.WHATSAPP_PERSONAL),
        content=TextContent(body="hello"),
    )
    result = await provider.send(event, "+12025550100")
    assert not result.success and result.metadata["retryable"] is False
    assert not list(tmp_path.iterdir())


def test_old_session_is_not_reused_or_replaced(tmp_path: Path) -> None:
    old_session = tmp_path / "session.db"
    old_session.write_bytes(b"previous session")
    with pytest.raises(TypeError, match="db"):
        WhatsAppPersonalSourceProvider(db=str(old_session))  # type: ignore[call-arg]
    assert old_session.read_bytes() == b"previous session"
