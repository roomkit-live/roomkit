"""How an output schema reads its URIs (RFC §21.2, RK-21.2-062, RMK-2327):
RFC 3986's grammar, its resolution and its normalization, as roomkit-rs's
engine reads them. What a schema does with them is in the conformance
scenarios (``an-output-schema-uri-is-read-as-rfc-3986``,
``an-output-schema-relative-root-identifier-is-resolved-once``).
"""

from __future__ import annotations

import pytest

from roomkit.tools._mcp_schema_uri import is_uri_reference, resolved

_BASE = "http://a/b/c/d;p?q"

# RFC 3986 section 5.4, its normal and abnormal examples, read strictly.
_EXAMPLES = {
    "g:h": "g:h",
    "g": "http://a/b/c/g",
    "./g": "http://a/b/c/g",
    "g/": "http://a/b/c/g/",
    "/g": "http://a/g",
    "//g": "http://g",
    "?y": "http://a/b/c/d;p?y",
    "g?y": "http://a/b/c/g?y",
    "#s": "http://a/b/c/d;p?q#s",
    "g#s": "http://a/b/c/g#s",
    "g?y#s": "http://a/b/c/g?y#s",
    ";x": "http://a/b/c/;x",
    "g;x": "http://a/b/c/g;x",
    "g;x?y#s": "http://a/b/c/g;x?y#s",
    "": "http://a/b/c/d;p?q",
    ".": "http://a/b/c/",
    "./": "http://a/b/c/",
    "..": "http://a/b/",
    "../": "http://a/b/",
    "../g": "http://a/b/g",
    "../..": "http://a/",
    "../../": "http://a/",
    "../../g": "http://a/g",
    "../../../g": "http://a/g",
    "../../../../g": "http://a/g",
    "/./g": "http://a/g",
    "/../g": "http://a/g",
    "g.": "http://a/b/c/g.",
    ".g": "http://a/b/c/.g",
    "g..": "http://a/b/c/g..",
    "..g": "http://a/b/c/..g",
    "./../g": "http://a/b/g",
    "./g/.": "http://a/b/c/g/",
    "g/./h": "http://a/b/c/g/h",
    "g/../h": "http://a/b/c/h",
    "g;x=1/./y": "http://a/b/c/g;x=1/y",
    "g;x=1/../y": "http://a/b/c/y",
    "g?y/./x": "http://a/b/c/g?y/./x",
    "g?y/../x": "http://a/b/c/g?y/../x",
    "g#s/./x": "http://a/b/c/g#s/./x",
    "g#s/../x": "http://a/b/c/g#s/../x",
    "http:g": "http:g",
}


@pytest.mark.parametrize(("reference", "target"), _EXAMPLES.items(), ids=list(_EXAMPLES))
def test_a_reference_resolves_as_rfc_3986_s_examples(reference: str, target: str) -> None:
    assert resolved(_BASE, reference) == target


@pytest.mark.parametrize(
    ("base", "reference", "target"),
    [
        # Under no absolute base, relative to json-schema:///, as roomkit-rs.
        ("", "./x", "x"),
        ("dir/outer", "../x", "x"),
        ("", "json-schema:///z", "z"),
        # Section 6.2.2: scheme and host in lower case, unreserved unescaped.
        ("", "HTTP://Other.invalid/Z", "http://other.invalid/Z"),
        ("", "z%41y%2f", "zAy%2F"),
        ("", "http://User@[::1]:8/x", "http://User@[::1]:8/x"),
        ("", "http://a%c3%a9.invalid/x", "http://a%C3%A9.invalid/x"),
        # Written relative, a first segment holding a colon would name a
        # scheme, a path starting with two slashes a host.
        ("", "./a:b", "json-schema:///a:b"),
        ("json-schema:///a:b", "c", "c"),
        ("", ".//x", "json-schema:////x"),
    ],
)
def test_a_reference_is_resolved_and_normalized(base: str, reference: str, target: str) -> None:
    assert resolved(base, reference) == target


@pytest.mark.parametrize(
    ("text", "valid"),
    [
        ("#/$defs/A[B]", False),
        ("#/$defs/A%5BB%5D", True),
        ("http://a.invalid:b/x", False),
        ("http://a.invalid:/x", True),
        ("1a:b", False),
        ("./1a:b", True),
        ("a b", False),
        ("é", False),
        ("%zz", False),
        ("#a#b", False),
        ("http://[::1]/x", True),
        ("http://[v1.x]/", True),
        ("http://[1.2.3.4]/", False),
        ("http://[::1%25eth0]/", False),
        ("http://[a@b]/", False),
        ("urn:example:x", True),
        ("", True),
    ],
)
def test_a_uri_reference_is_what_rfc_3986_s_grammar_writes(text: str, valid: bool) -> None:
    assert is_uri_reference(text) is valid
