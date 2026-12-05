"""The masking of a URL's user information and of the URL pieces a parser's
refusal repeats (``roomkit.providers._url_refusal``), as a Buzz source and
relay say a failure: ``without_urls_user_information`` after
``without_refused_url_pieces``."""

from __future__ import annotations

import time

import pytest

from roomkit.providers._url_refusal import (
    without_refused_url_pieces,
    without_urls_user_information,
)

NFKC = " contains invalid characters under NFKC normalization"
NOT_AN_ADDRESS = " does not appear to be an IPv4 or IPv6 address"


def said(text: str) -> str:
    return without_urls_user_information(without_refused_url_pieces(text))


# A URL's user information runs from its scheme's "://" to the last "@"
# before a whitespace, "/", "?" or "#"; its scheme is the run of a scheme's
# signs before the "://", from its first letter. urllib's NFKC refusal runs
# from "netloc '" to the last quote its words follow on the line. A host
# named as no address is the leftmost string repr() writes that ends right
# before ipaddress's words.
@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("see 1+ws://u:p@h/x", "see 1+ws://h/x"),
        ("12://u:p@h", "12://u:p@h"),
        ("ws://u:p@a@h b@c", "ws://h b@c"),
        ("ws://u:p@h/x@y", "ws://h/x@y"),
        ("ws://u:p\u3000x@h", "ws://u:p\u3000x@h"),
        ("a@ws://u:p@h ftp://a:b@c", "a@ws://h ftp://c"),
        ("ws://a://b@c", "ws://a://c"),
        (f"x netloc 'a'{NFKC}'{NFKC} tail", f"x netloc '***'{NFKC} tail"),
        (f"netloc 'a'{NFKC}\nnetloc 'b'{NFKC}", f"netloc '***'{NFKC}\nnetloc '***'{NFKC}"),
        (f"netloc 'a\nb'{NFKC}", f"netloc 'a\nb'{NFKC}"),
        (f"x'a'b'{NOT_AN_ADDRESS}", f"x'a'***'{NOT_AN_ADDRESS}"),
        (f"'a\\\nb'{NOT_AN_ADDRESS}", f"'a\\\nb'{NOT_AN_ADDRESS}"),
    ],
    ids=[
        "a_scheme_from_its_first_letter",
        "no_letter_no_scheme",
        "up_to_the_last_at",
        "up_to_a_slash",
        "up_to_a_whitespace",
        "each_url",
        "a_colon_slash_slash_in_the_user_information",
        "nfkc_up_to_the_last_quote",
        "nfkc_on_each_line",
        "nfkc_on_one_line",
        "no_address_from_the_string_that_ends_before_the_words",
        "no_address_with_a_backslash_before_a_line_feed",
    ],
)
def test_a_text_is_masked_as_the_rule_reads_it(text: str, masked: str) -> None:
    assert said(text) == masked


# Each took seconds as a regular expression, the square of its length
# (RMK-2525): a run of a scheme's signs no "://" ends, "netloc '" repeated
# on a line the refusal's words do not end, and a quote then escaped quotes
# no quote closes. The bound leaves room for a loaded runner: each took
# 2 s or more before, milliseconds after.
@pytest.mark.wallclock
@pytest.mark.parametrize(
    "text",
    ["x" * 60_000, "netloc '" * 25_000, "'" + "\\'" * 20_000],
    ids=["a_run_of_a_scheme_s_signs", "netloc_repeated_on_a_line", "escaped_quotes"],
)
def test_a_long_text_is_masked_in_a_time_its_length_bounds(text: str) -> None:
    started = time.perf_counter()
    assert said(text) == text
    assert time.perf_counter() - started < 1.0
