"""The implementation's own platform channels, over its public mock providers.

roomkit-specs ``conformance/README.md`` (Setup, ``platform``; the call
``channel.read``; the expectation ``provider_sends``) defines them: a channel
of a platform type of Appendix A, built by its type's factory, whose provider
is the public mock of the type's provider interface. This module builds them
on the Python core and reads what each mock recorded.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from roomkit.channels import (
    BuzzChannel,
    CLIChannel,
    DiscordChannel,
    EmailChannel,
    HTTPChannel,
    IMessageChannel,
    MessengerChannel,
    RCSChannel,
    SMSChannel,
    TeamsChannel,
    TelegramChannel,
    WhatsAppChannel,
    WhatsAppPersonalChannel,
)
from roomkit.channels.base import Channel
from roomkit.providers.buzz import MockBuzzProvider
from roomkit.providers.discord import MockDiscordProvider
from roomkit.providers.email import MockEmailProvider
from roomkit.providers.http import MockHTTPProvider
from roomkit.providers.imessage import MockIMessageProvider
from roomkit.providers.messenger import MockMessengerProvider
from roomkit.providers.rcs import MockRCSProvider
from roomkit.providers.sms import MockSMSProvider
from roomkit.providers.teams import MockTeamsProvider
from roomkit.providers.telegram import MockTelegramProvider
from roomkit.providers.whatsapp import MockWhatsAppProvider


@dataclass(frozen=True)
class _Type:
    """A platform type: its factory, the options it takes with the type of
    each, and the public mock of its provider interface (``None``: the
    channel takes none)."""

    factory: Callable[..., Channel]
    options: Mapping[str, type] = field(default_factory=dict)
    mock: Callable[[], Any] | None = None


# How a shape problem names the type an option takes.
_KINDS: dict[type, str] = {str: "a string", bool: "a boolean"}

_TYPES: dict[str, _Type] = {
    "sms": _Type(SMSChannel, {"from_number": str}, MockSMSProvider),
    "email": _Type(EmailChannel, {"from_address": str}, MockEmailProvider),
    "whatsapp": _Type(WhatsAppChannel, mock=MockWhatsAppProvider),
    # Its provider implements the WhatsApp provider interface (Appendix A.4).
    "whatsapp_personal": _Type(WhatsAppPersonalChannel, mock=MockWhatsAppProvider),
    "imessage": _Type(IMessageChannel, mock=MockIMessageProvider),
    "messenger": _Type(MessengerChannel, mock=MockMessengerProvider),
    "teams": _Type(TeamsChannel, mock=MockTeamsProvider),
    "rcs": _Type(RCSChannel, {"fallback": bool}, MockRCSProvider),
    "telegram": _Type(TelegramChannel, mock=MockTelegramProvider),
    "webhook": _Type(HTTPChannel, mock=MockHTTPProvider),
    "discord": _Type(DiscordChannel, mock=MockDiscordProvider),
    "buzz": _Type(BuzzChannel, mock=MockBuzzProvider),
}


def platform_problems(channel: Mapping[str, Any], path: str) -> list[str]:
    """What the runner cannot read of a ``platform`` channel: a type with no
    factory, an option its type's factory does not take, another member."""
    found = [f"{path}: {name}" for name in channel if name not in {"id", "type", "platform"}]
    kind = channel.get("type")
    if kind != "cli" and kind not in _TYPES:
        found.append(f"{path}.type: no platform type {kind!r}")
    options = channel["platform"]
    if not isinstance(options, Mapping):
        return [*found, f"{path}.platform: expected an object"]
    taken = _TYPES[kind].options if kind in _TYPES else {}
    for name, value in options.items():
        if name not in taken:
            found.append(f"{path}.platform: {name}")
        elif not isinstance(value, taken[name]):
            found.append(f"{path}.platform.{name}: expected {_KINDS[taken[name]]}")
    return found


@dataclass
class PlatformProviders:
    """The mock provider of each platform channel the run built, by channel
    id, and how many sends each held when the steps started: a send of the
    setup is not compared (README, Setup)."""

    _mocks: dict[str, list[Any]] = field(default_factory=dict)
    _marks: dict[int, int] = field(default_factory=dict)

    def build(self, spec: Mapping[str, Any]) -> Channel:
        """The channel *spec* describes, its type's factory over its mock."""
        if spec["type"] == "cli":
            return CLIChannel(spec["id"])
        kind = _TYPES[spec["type"]]
        kwargs = dict(spec["platform"])
        if kind.mock is not None:
            mock = kind.mock()
            self._mocks.setdefault(spec["id"], []).append(mock)
            kwargs["provider"] = mock
        return kind.factory(spec["id"], **kwargs)

    def start(self) -> None:
        """The steps start: what each mock holds now is the setup's."""
        for mocks in self._mocks.values():
            for mock in mocks:
                self._marks[id(mock)] = len(_sends(mock))

    def observe(self) -> dict[str, dict[str, list[dict[str, Any]]]]:
        """Per room and channel, each send of the steps, as its mock records
        it, its event serialized as delivered (README, ``provider_sends``)."""
        observed: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for channel_id, mocks in self._mocks.items():
            for mock in mocks:
                for send in _sends(mock)[self._marks.get(id(mock), 0) :]:
                    event = send["event"]
                    record = {**send, "event": event.model_dump(mode="json")}
                    per_room = observed.setdefault(event.room_id, {})
                    per_room.setdefault(channel_id, []).append(record)
        return observed


def _sends(mock: Any) -> list[dict[str, Any]]:
    """The sends *mock* recorded: the RCS mock keeps them as its calls."""
    return mock.calls if isinstance(mock, MockRCSProvider) else mock.sent


def channel_declaration(channel: Channel) -> dict[str, Any]:
    """What a registered channel declares (README, ``channel.read``)."""
    return {
        "channel_type": str(channel.channel_type),
        "category": str(channel.category),
        "direction": str(channel.direction),
        "capabilities": channel.capabilities().model_dump(mode="json"),
    }
