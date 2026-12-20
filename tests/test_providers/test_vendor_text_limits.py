"""What a vendor takes of a message's text, through the kit (RMK-2396).

The channels declare the limits of their platform (SMS 1600, WhatsApp 4096,
RCS 8000), and the router cuts a text to them (RFC §6.6). A vendor takes
less: each provider cuts its text to its vendor's own limit, with the same
rule and marker. Each fake wire keeps the text it is sent, and refuses
what its vendor documents refusing: Twilio a body past 1600 characters
(21617) on every channel; Telnyx an SMS past ten segments. A carrier may
refuse a long UCS-2 SMS that Twilio's API took, which Twilio reports later
(30019): the tests assert the text sent.
"""

from __future__ import annotations

import json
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
from roomkit.providers.telnyx import (
    TelnyxConfig,
    TelnyxRCSConfig,
    TelnyxRCSProvider,
    TelnyxSMSProvider,
)
from roomkit.providers.twilio import (
    TwilioConfig,
    TwilioRCSConfig,
    TwilioRCSProvider,
    TwilioSMSProvider,
    TwilioWhatsAppProvider,
)
from tests.test_providers.sms_wire import SMSWire

NUMBER = "+15145551234"
EMOJI = "\N{GRINNING FACE}"

# What the fakes know of GSM-7: the characters these tests send. The
# extension table's take two septets.
_GSM7 = {"a", "."}
_GSM7_EXTENSION = {"\N{EURO SIGN}", "["}


def _sms_rule(gsm7: int, ucs2: int) -> Callable[[str, bool], bool]:
    """A vendor's rule for an SMS: *gsm7* septets for a text all in GSM-7,
    else *ucs2* UTF-16 code units; an MMS's text is not counted so."""

    def takes(text: str, mms: bool) -> bool:
        if mms:
            return True
        if all(char in _GSM7 or char in _GSM7_EXTENSION for char in text):
            return len(text) + sum(char in _GSM7_EXTENSION for char in text) <= gsm7
        return len(text.encode("utf-16-le")) // 2 <= ucs2

    return takes


def _characters(limit: int) -> Callable[[str, bool], bool]:
    return lambda text, _mms: len(text) <= limit


class _Wire:
    """A vendor's Messages API: it keeps each text it is sent, and refuses
    one its vendor's rule refuses as the vendor does (400)."""

    def __init__(self, server: SMSWire, takes: Callable[[str, bool], bool], *, form: bool) -> None:
        self.texts: list[str] = []
        self.url = server.url
        server.handler = self._answer
        self._takes = takes
        self._form = form

    def _answer(self, request: httpx2.Request) -> httpx2.Response:
        if self._form:
            # Twilio: a form, and Twilio's refusal of a body past its limit.
            form = parse_qs(request.content.decode())
            text, mms = form["Body"][0], "MediaUrl0" in form
            taken = httpx2.Response(201, json={"sid": "SM1", "status": "queued"})
            said = "The concatenated message body exceeds the 1600 character limit."
            refused = httpx2.Response(400, json={"code": 21617, "message": said})
        else:
            # Telnyx: JSON.
            payload = json.loads(request.content)
            text, mms = payload["text"], "media_urls" in payload
            taken = httpx2.Response(200, json={"data": {"id": "m1", "type": "RCS"}})
            refused = httpx2.Response(400, json={"errors": [{"detail": "Text too long."}]})
        self.texts.append(text)
        return taken if self._takes(text, mms) else refused


def _twilio_sms(wire: _Wire) -> TransportChannel:
    provider = TwilioSMSProvider(
        TwilioConfig(api_base_url=wire.url, account_sid="AC1", auth_token="t", from_number=NUMBER)
    )
    return SMSChannel("vendor", provider=provider)


def _twilio_whatsapp(wire: _Wire) -> TransportChannel:
    config = TwilioConfig(
        api_base_url=wire.url, account_sid="AC1", auth_token="t", from_number=NUMBER
    )
    provider = TwilioWhatsAppProvider(config)
    return WhatsAppChannel("vendor", provider=provider)


def _twilio_rcs(wire: _Wire) -> TransportChannel:
    config = TwilioRCSConfig(
        api_base_url=wire.url, account_sid="AC1", auth_token="t", messaging_service_sid="MG1"
    )
    provider = TwilioRCSProvider(config)
    return RCSChannel("vendor", provider=provider)


def _telnyx_sms(wire: _Wire) -> TransportChannel:
    provider = TelnyxSMSProvider(
        TelnyxConfig(api_base_url=wire.url, api_key="k", from_number=NUMBER)
    )
    return SMSChannel("vendor", provider=provider)


def _telnyx_rcs(wire: _Wire) -> TransportChannel:
    provider = TelnyxRCSProvider(
        TelnyxRCSConfig(api_base_url=wire.url, api_key="k", agent_id="agent")
    )
    return RCSChannel("vendor", provider=provider)


# Each vendor: its channel over a wire, the rule its wire applies, and
# whether the wire is form-encoded (Twilio) or JSON (Telnyx).
VENDORS: dict[
    str, tuple[Callable[[_Wire], TransportChannel], Callable[[str, bool], bool], bool]
] = {
    "twilio-sms": (_twilio_sms, _characters(1600), True),
    "twilio-whatsapp": (_twilio_whatsapp, _characters(1600), True),
    "twilio-rcs": (_twilio_rcs, _characters(1600), True),
    "telnyx-sms": (_telnyx_sms, _sms_rule(1530, 670), False),
    "telnyx-rcs": (_telnyx_rcs, _characters(3072), False),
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
    # Telnyx SMS: 1530 septets, 670 UTF-16 units.
    pytest.param("telnyx-sms", "a" * 1530, "a" * 1530, id="telnyx-sms-gsm7-at-limit"),
    pytest.param("telnyx-sms", "a" * 1531, "a" * 1527 + "...", id="telnyx-sms-gsm7-one-past"),
    pytest.param(
        "telnyx-sms", EMOJI + "a" * 668, EMOJI + "a" * 668, id="telnyx-sms-emoji-at-limit"
    ),
    pytest.param(
        "telnyx-sms", EMOJI + "a" * 669, EMOJI + "a" * 665 + "...", id="telnyx-sms-emoji-one-past"
    ),
    pytest.param(
        "telnyx-sms",
        EURO * 400 + BRACKET * 365,
        EURO * 400 + BRACKET * 365,
        id="telnyx-sms-extension-at-limit",
    ),
    pytest.param(
        "telnyx-sms",
        EURO * 400 + BRACKET * 366,
        EURO * 400 + BRACKET * 363 + "...",
        id="telnyx-sms-extension-one-past",
    ),
    pytest.param(
        "telnyx-sms",
        "a" * 1000 + E_CIRCUMFLEX,
        "a" * 1000 + "...",
        id="telnyx-sms-cut-in-gsm7-before-ucs2",
    ),
    # Telnyx RCS: 3072 characters.
    pytest.param("telnyx-rcs", "a" * 3072, "a" * 3072, id="telnyx-rcs-at-limit"),
    pytest.param("telnyx-rcs", "a" * 3073, "a" * 3069 + "...", id="telnyx-rcs-one-past"),
]


@pytest.mark.parametrize(("vendor", "text", "sent"), CASES)
async def test_a_text_reaches_the_vendor_cut_to_what_it_takes(
    vendor: str, text: str, sent: str, sms_wire: SMSWire
) -> None:
    """Sent through the kit as an integrator sends it, a text the channel
    lets through reaches the vendor within the vendor's own limit: whole
    when it fits, cut by RFC §6.6's rule (``...``) when it does not."""
    assert await _sent(sms_wire, vendor, TextContent(body=text)) == [sent]


@pytest.mark.parametrize("vendor", ["twilio-sms", "telnyx-sms"])
async def test_an_mms_text_is_not_cut_as_an_sms(vendor: str, sms_wire: SMSWire) -> None:
    """An MMS (a picture and its caption) is no SMS: Twilio takes 1600
    characters of its body and does not segment it, Telnyx documents no
    limit for it. Its text reaches the vendor as the channel cut it, past
    what an SMS in UCS-2 takes."""
    # 900 characters, 1800 UTF-16 units: past what an SMS in UCS-2 takes.
    caption = EMOJI * 900
    picture = MediaContent(url="https://cdn.test/a.jpg", mime_type="image/jpeg", caption=caption)
    assert await _sent(sms_wire, vendor, picture) == [caption]


async def _sent(server: SMSWire, vendor: str, content: EventContent) -> list[str]:
    """The texts the vendor's wire got of *content*, sent through the kit;
    the delivery succeeded."""
    build, takes, form = VENDORS[vendor]
    if not vendor.endswith("-rcs"):
        pytest.importorskip("roomkit_providers")
    wire = _Wire(server, takes, form=form)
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
