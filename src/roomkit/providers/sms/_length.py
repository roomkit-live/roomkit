"""What an SMS provider takes of one message's text (RMK-2396).

A vendor counts an SMS in the encoding it sends it in: a text all in the GSM
7-bit default alphabet (3GPP TS 23.038) in septets, a character of the
alphabet's extension table taking two (the escape, then the character);
another text in UCS-2, in UTF-16 code units, an emoji taking two. Each
vendor takes its own number of each, at most the channel's ``max_length``.
"""

from __future__ import annotations

from collections.abc import Callable

from roomkit.core._max_length import CUT_MARKER

GSM7_BASIC = frozenset(
    "@£$¥èéùìòÇ\nØø\rÅå"
    "Δ_ΦΓΛΩΠΨΣΘΞÆæßÉ"
    " !\"#¤%&'()*+,-./0123456789:;<=>?"
    "¡ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÑÜ§"
    "¿abcdefghijklmnopqrstuvwxyzäöñüà"
)
"""The GSM 7-bit default alphabet, but its escape to the extension table."""

GSM7_EXTENSION = frozenset("\f^{}\\[~]|€")
"""The characters of the GSM 7-bit extension table: two septets each."""


def sms_cut(text: str, *, gsm7: int, ucs2: int) -> str:
    """*text* cut by RFC §6.6's rule to what a vendor takes of one SMS, in
    the encoding of the text it is sent: *gsm7* septets for a text all in
    the GSM 7-bit alphabet, else *ucs2* UTF-16 code units. A cut to *ucs2*
    that keeps only GSM-7 characters is sent in septets, so the text is cut
    to *gsm7* instead, before its first character outside GSM-7. The cut
    ends with :data:`CUT_MARKER`, three septets or three units, and never
    splits a character. The same string when it fits."""
    if all(map(_in_gsm7, text)):
        return _cut_counted(text, gsm7, _septets)
    in_ucs2 = _cut_counted(text, ucs2, _utf16_units)
    if in_ucs2 == text or not all(map(_in_gsm7, in_ucs2)):
        return in_ucs2
    outside = next(end for end, char in enumerate(text) if not _in_gsm7(char))
    marker = _marker(gsm7)
    return text[: _fitting(text[:outside], gsm7 - len(marker), _septets)] + marker


def _in_gsm7(char: str) -> bool:
    return char in GSM7_BASIC or char in GSM7_EXTENSION


def _septets(char: str) -> int:
    return 2 if char in GSM7_EXTENSION else 1


def _utf16_units(char: str) -> int:
    return 2 if ord(char) > 0xFFFF else 1


def _cut_counted(text: str, limit: int, size: Callable[[str], int]) -> str:
    """*text* cut to *limit* as *size* counts each character, as
    ``core._max_length._cut`` cuts code points: with the marker within the
    limit, without it below four."""
    if sum(map(size, text)) <= limit:
        return text
    marker = _marker(limit)
    return text[: _fitting(text, limit - len(marker), size)] + marker


def _marker(limit: int) -> str:
    """What ends a text cut to *limit*: no marker below four."""
    return CUT_MARKER if limit > len(CUT_MARKER) else ""


def _fitting(text: str, room: int, size: Callable[[str], int]) -> int:
    """How many of *text*'s first characters fit in *room* as *size* counts
    each."""
    used = 0
    for end, char in enumerate(text):
        used += size(char)
        if used > room:
            return end
    return len(text)
