"""``multipleOf`` as a counted check applies it
(:mod:`~roomkit.tools._mcp_counted_validator`): exactly, each number read as
the decimal JSON writes it (RK-21.2-062, RMK-2327).

``jsonschema`` divides the floats a result and a schema hold: 0.07 by 0.01
gives 7.000000000000001, so a result of seven hundredths fails a schema
asking for hundredths. JSON writes a number as a decimal, and roomkit-rs reads
it so: an integer as itself, a float as the shortest decimal that reads back
as it, which ``repr`` writes. Read so, a quotient is exact as a ``Fraction``.

``jsonschema`` comes with the ``mcp`` extra: imported where it is used.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any


def multiple_of(validator: Any, divisor: Any, instance: Any, schema: Any) -> Any:
    """``jsonschema``'s ``multipleOf``, its error written alike, dividing the
    decimals JSON writes; ``jsonschema``'s own where *divisor* is no number,
    in a place no meta-schema checks, which fails as it applies it."""
    from jsonschema import _keywords
    from jsonschema.exceptions import ValidationError

    if not isinstance(divisor, int | float):
        yield from _keywords.multipleOf(validator, divisor, instance, schema)
        return
    if not validator.is_type(instance, "number"):
        return
    if not _is_multiple(instance, divisor):
        yield ValidationError(f"{instance!r} is not a multiple of {divisor}")


def _is_multiple(value: int | float, divisor: int | float) -> bool:
    """Whether *value* is a whole number of *divisor*, both read as decimals.
    A float no decimal writes, an infinity or NaN, is a multiple of nothing."""
    value_read, divisor_read = _decimal(value), _decimal(divisor)
    if value_read is None or divisor_read is None:
        return False
    return (value_read / divisor_read).denominator == 1


def _decimal(number: int | float) -> Fraction | None:
    """*number* as the decimal JSON writes it; ``None`` for a float none
    writes."""
    if isinstance(number, int):
        return Fraction(number)
    return Fraction(repr(number)) if math.isfinite(number) else None
