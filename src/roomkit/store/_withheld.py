"""A database driver's refusal of a value a store writes, raised without the
value (RFC §14.3).

asyncpg refuses a value in two ways, both its ``DataError``, SQLSTATE class
22. Its client refuses a value it cannot encode (a lone surrogate in a
text, an object its JSON codec cannot write) with "invalid input for query
argument $N:" then the value's ``repr``; the server refuses one it cannot
take (a NUL in a JSON text) with its own words, and its error's ``context``
quotes the JSON it read. Either would put a provider's payload or a secret
in the caller's error and its log. SQLite's driver refuses a text with a lone
surrogate, which no UTF-8 holds, with a ``UnicodeEncodeError`` whose
arguments carry the whole text, and pydantic a record's JSON holding one
(RMK-2570). A store's write runs its driver's calls under
:func:`values_withheld`, which raises a ``ValueError`` naming the record,
the column where the driver names one, and the SQLSTATE, or the error's
class where it has none, never the value; the driver's error is neither its
cause nor its context.
"""

from __future__ import annotations

import re
from collections.abc import Generator, Sequence
from contextlib import contextmanager

# The start of the words asyncpg's client refuses a query argument in: the
# argument's number is all that is read of them.
_QUERY_ARGUMENT = re.compile(r"invalid input for query argument \$(\d+)\b")


@contextmanager
def values_withheld(
    what: str,
    refused: type[Exception] | tuple[type[Exception], ...],
    columns: Sequence[str] | None = None,
) -> Generator[None, None, None]:
    """Run a store's write of *what* (``"a participant"``), raising the
    driver's refusal of one of its values, an error of *refused* (asyncpg's
    ``DataError``, sqlite3's ``UnicodeEncodeError``), as ``ValueError``
    without the value: "a participant holds a value the database refuses
    (22P05)".

    Where the driver's client names the query argument it refused and
    *columns* names the write's columns in their arguments' order, the
    column is named: "a participant's display_name holds a value the
    database refuses (22000)". The error's SQLSTATE is named, else its
    class's name. Nothing else of the driver's error is read, and none of it
    is kept: the refusal has no cause and no context.
    """
    try:
        yield
    except refused as error:
        code = getattr(error, "sqlstate", None) or type(error).__name__
        column = _refused_column(error, columns)
    else:
        return
    where = what if column is None else f"{what}'s {column}"
    try:
        raise ValueError(f"{where} holds a value the database refuses ({code})")
    except ValueError as refusal:
        # Raised while the driver's error is still in flight, the refusal
        # would take it as its context: dropped, so that nothing keeps it.
        refusal.__context__ = None
        refusal.__suppress_context__ = True
        raise


def _refused_column(error: Exception, columns: Sequence[str] | None) -> str | None:
    """The column of the query argument the driver's client says it
    refused, where *columns* names it; None otherwise."""
    if not columns or not error.args or not isinstance(error.args[0], str):
        return None
    named = _QUERY_ARGUMENT.match(error.args[0])
    if named is None:
        return None
    index = int(named.group(1)) - 1
    return columns[index] if 0 <= index < len(columns) else None
