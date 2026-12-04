"""What a vendor takes of a message's text, through the kit (RMK-2396).

The channels declare the limits of their platform (SMS 1600, WhatsApp 4096,
RCS 8000), and the router cuts a text to them (RFC §6.6). A vendor takes
less: each provider cuts its text to its vendor's own limit, with the same
rule and marker. Each fake wire keeps the text it is sent, and refuses
what its vendor documents refusing: Twilio a body past 1600 characters
(21617) on every channel. A carrier may refuse a long UCS-2 SMS that
Twilio's API took, which Twilio reports later (30019): the tests assert the
text sent.
"""

from __future__ import annotations

from collections.abc import Callable
from urllib.parse import parse_qs

import httpx2
import pytest

from roomkit import RoomKit
from roomkit.channels import (
    RCSChannel,
    SMSChannel,
    TransportChannel,
    WebSocketChannel,
    WhatsAppChannel,
)
from roomkit.models.event import EventContent, MediaContent, TextContent
from roomkit.providers.twilio import (
    TwilioConfig,
    TwilioRCSConfig,
    TwilioRCSProvider,
    TwilioSMSProvider,
    TwilioWhatsAppProvider,
)

NUMBER = "+15145551234"
EMOJI = "\N{GRINNING FACE}"


def _characters(limit: int) -> Callable[[str], bool]:
    return lambda text: len(text) <= limit


class _Wire:
    """A vendor's Messages API: it keeps each text it is sent, and refuses
    one its vendor's rule refuses as the vendor does (400)."""

    def __init__(self, takes: Callable[[str], bool]) -> None:
        self.texts: list[str] = []
        self._takes = takes

    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self._answer)

    def _answer(self, request: httpx2.Request) -> httpx2.Response:
        # Twilio: a form, and Twilio's refusal of a body past its limit.
        text = parse_qs(request.content.decode())["Body"][0]
        taken = httpx2.Response(201, json={"sid": "SM1", "status": "queued"})
        said = "The concatenated message body exceeds the 1600 character limit."
        refused = httpx2.Response(400, json={"code": 21617, "message": said})
        self.texts.append(text)
        return taken if self._takes(text) else refused


def _twilio_sms(wire: _Wire) -> TransportChannel:
    provider = TwilioSMSProvider(
        TwilioConfig(account_sid="AC1", auth_token="t", from_number=NUMBER)
    )
    provider._client = httpx2.AsyncClient(transport=wire.transport())
    return SMSChannel("vendor", provider=provider)


def _twilio_whatsapp(wire: _Wire) -> TransportChannel:
    config = TwilioConfig(account_sid="AC1", auth_token="t", from_number=NUMBER)
    provider = TwilioWhatsAppProvider(config)
    provider._messages._client = httpx2.AsyncClient(transport=wire.transport())
    return WhatsAppChannel("vendor", provider=provider)


def _twilio_rcs(wire: _Wire) -> TransportChannel:
    config = TwilioRCSConfig(account_sid="AC1", auth_token="t", messaging_service_sid="MG1")
    provider = TwilioRCSProvider(config)
    provider._client = httpx2.AsyncClient(transport=wire.transport())
    return RCSChannel("vendor", provider=provider)


# Each vendor: its channel over a wire, and the rule its wire applies.
VENDORS: dict[str, tuple[Callable[[_Wire], TransportChannel], Callable[[str], bool]]] = {
    "twilio-sms": (_twilio_sms, _characters(1600)),
    "twilio-whatsapp": (_twilio_whatsapp, _characters(1600)),
    "twilio-rcs": (_twilio_rcs, _characters(1600)),
}

EURO, BRACKET = "\N{EURO SIGN}", "["
# Outside GSM-7, as the emoji: a text that holds it is sent in UCS-2.
E_CIRCUMFLEX = "\N{LATIN SMALL LETTER E WITH CIRCUMFLEX}"

CASES = [
    # Twilio SMS: 1600 septets, 1600 UTF-16 units, as the API takes them.
    pytest.param("twilio-sms", "a" * 1600, "a" * 1600, id="twilio-sms-gsm7-at-limit"),
    pytest.param("twilio-sms", "a" * 1601, "a" * 1597 + "...", id="twilio-sms-gsm7-one-past"),
    # Past 700 units, the glossary's concatenated length, the API takes it.
    pytest.param(
        "twilio-sms",
        "a" * 1000 + E_CIRCUMFLEX,
        "a" * 1000 + E_CIRCUMFLEX,
        id="twilio-sms-ucs2-past-700-units",
    ),
    pytest.param(
        "twilio-sms", EMOJI + "a" * 1598, EMOJI + "a" * 1598, id="twilio-sms-emoji-at-limit"
    ),
    pytest.param(
        "twilio-sms",
        EMOJI + "a" * 1599,
        EMOJI + "a" * 1595 + "...",
        id="twilio-sms-emoji-one-past",
    ),
    pytest.param(
        "twilio-sms",
        EURO * 400 + BRACKET * 400,
        EURO * 400 + BRACKET * 400,
        id="twilio-sms-extension-at-limit",
    ),
    pytest.param(
        "twilio-sms",
        EURO * 400 + BRACKET * 401,
        EURO * 400 + BRACKET * 398 + "...",
        id="twilio-sms-extension-one-past",
    ),
    # A cut to 1600 units would keep GSM-7 alone, which goes out in septets:
    # the text is cut to 1600 septets instead, before the emoji.
    pytest.param(
        "twilio-sms",
        EURO * 1599 + EMOJI,
        EURO * 798 + "...",
        id="twilio-sms-cut-in-gsm7-before-ucs2",
    ),
    # Twilio WhatsApp: 1600 characters, whatever the encoding.
    pytest.param("twilio-whatsapp", "a" * 1600, "a" * 1600, id="twilio-whatsapp-at-limit"),
    pytest.param("twilio-whatsapp", "a" * 1601, "a" * 1597 + "...", id="twilio-whatsapp-one-past"),
    # 900 characters, 1800 UTF-16 units: an SMS in UCS-2 would be cut.
    pytest.param(
        "twilio-whatsapp", EMOJI * 900, EMOJI * 900, id="twilio-whatsapp-emoji-is-no-sms"
    ),
    # Twilio RCS: 1600 characters.
    pytest.param("twilio-rcs", "a" * 1600, "a" * 1600, id="twilio-rcs-at-limit"),
    pytest.param("twilio-rcs", "a" * 1601, "a" * 1597 + "...", id="twilio-rcs-one-past"),
]


@pytest.mark.parametrize(("vendor", "text", "sent"), CASES)
async def test_a_text_reaches_the_vendor_cut_to_what_it_takes(
    vendor: str, text: str, sent: str
) -> None:
    """Sent through the kit as an integrator sends it, a text the channel
    lets through reaches the vendor within the vendor's own limit: whole
    when it fits, cut by RFC §6.6's rule (``...``) when it does not."""
    assert await _sent(vendor, TextContent(body=text)) == [sent]


@pytest.mark.parametrize("vendor", ["twilio-sms"])
async def test_an_mms_text_is_not_cut_as_an_sms(vendor: str) -> None:
    """An MMS (a picture and its caption) is no SMS: Twilio takes 1600
    characters of its body and does not segment it. Its text reaches the
    vendor as the channel cut it, past what an SMS in UCS-2 takes."""
    # 900 characters, 1800 UTF-16 units: past what an SMS in UCS-2 takes.
    caption = EMOJI * 900
    picture = MediaContent(url="https://cdn.test/a.jpg", mime_type="image/jpeg", caption=caption)
    assert await _sent(vendor, picture) == [caption]


async def _sent(vendor: str, content: EventContent) -> list[str]:
    """The texts the vendor's wire got of *content*, sent through the kit;
    the delivery succeeded."""
    build, takes = VENDORS[vendor]
    wire = _Wire(takes)
    channel = build(wire)
    kit = RoomKit()
    kit.register_channel(WebSocketChannel("app"))
    kit.register_channel(channel)
    await kit.create_room(room_id="r1")
    await kit.attach_channel("r1", "app")
    await kit.attach_channel("r1", "vendor", metadata={channel.recipient_key: "+15145559999"})

    event = await kit.send_event("r1", "app", content, participant_id="u1")
    stored = await kit.store.get_event(event.id)
    await kit.close()

    assert stored is not None
    # A delivery that succeeded records nothing on the event.
    assert stored.delivery_results == {}
    return wire.texts
