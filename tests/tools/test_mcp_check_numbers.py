"""``multipleOf`` in an output schema, checked exactly (RFC §21.2,
RK-21.2-062, RMK-2327). The decimals both implementations read alike are in
the conformance scenario ``an-output-schema-multiple-of-is-checked-exactly``;
these are numbers only Python's JSON reads, which roomkit-rs's refuses.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from roomkit.tools._mcp_result import check_structured_content

pytest.importorskip("jsonschema")


@pytest.mark.parametrize(
    ("value", "divisor", "multiple"),
    [
        (float("nan"), 0.5, False),
        (float("inf"), 0.5, False),
        (7 * 10**400, 7, True),
        (10**400 + 1, 7, False),
        (7 * 10**400, 0.07, True),
    ],
    ids=["nan", "infinity", "an-integer-past-a-float", "not-a-multiple", "of-a-decimal"],
)
def test_a_number_no_float_holds_is_checked_too(value: Any, divisor: Any, multiple: bool) -> None:
    schema = {"properties": {"v": {"multipleOf": divisor}}}
    result = SimpleNamespace(structured_content={"v": value})
    if multiple:
        check_structured_content("count", schema, result)
        return
    with pytest.raises(RuntimeError, match="^Invalid structured content.*is not a multiple of"):
        check_structured_content("count", schema, result)
