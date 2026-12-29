"""A database driver's refusal of a value a store writes, raised without the
value (``roomkit_providers._shared._withheld``, RMK-2542)."""

from __future__ import annotations

import traceback

import pytest
from roomkit_providers._shared._withheld import values_withheld

SECRET = "s3cr3t-token"
COLUMNS = ("room_id", "id", "channel_id", "display_name")


class _RefusedError(Exception):
    """A driver's refusal, as asyncpg's DataError is: its SQLSTATE beside
    words that quote the value."""

    sqlstate = "22000"
    context: str | None = None


class _UnnumberedError(Exception):
    """A driver's refusal with no SQLSTATE."""


def _refusal(error: Exception, columns: tuple[str, ...] | None = COLUMNS) -> ValueError:
    with (
        pytest.raises(ValueError) as caught,
        values_withheld("a participant", _RefusedError, columns),
    ):
        raise error
    return caught.value


def _shown(error: BaseException) -> str:
    """All a log or a traceback shows of *error*, its chain included."""
    return "".join(traceback.format_exception(error))


@pytest.mark.parametrize(
    ("error", "columns", "said"),
    [
        # The client's refusal of an argument: its column, where the write
        # names its columns.
        (
            _RefusedError(f"invalid input for query argument $4: '{SECRET}\\ud800' (surrogates)"),
            COLUMNS,
            "a participant's display_name holds a value the database refuses (22000)",
        ),
        (
            _RefusedError(f"invalid input for query argument $4: '{SECRET}' (surrogates)"),
            None,
            "a participant holds a value the database refuses (22000)",
        ),
        (
            _RefusedError(f"invalid input for query argument $9: '{SECRET}' (surrogates)"),
            COLUMNS,
            "a participant holds a value the database refuses (22000)",
        ),
        # The server's refusal: its words, never read, and its SQLSTATE.
        (
            _RefusedError("unsupported Unicode escape sequence"),
            COLUMNS,
            "a participant holds a value the database refuses (22000)",
        ),
    ],
    ids=["column", "no columns", "argument past the columns", "server's words"],
)
def test_a_refused_value_is_named_by_its_record_and_column_never_itself(
    error: Exception, columns: tuple[str, ...] | None, said: str
) -> None:
    refusal = _refusal(error, columns)
    assert str(refusal) == said
    assert (refusal.__cause__, refusal.__context__) == (None, None)
    assert SECRET not in _shown(refusal)


def test_a_server_s_context_quoting_the_value_is_not_kept() -> None:
    error = _RefusedError("unsupported Unicode escape sequence")
    error.context = f'JSON data, line 1: {{"v": "{SECRET}\\u0000...'
    refusal = _refusal(error)
    assert SECRET not in _shown(refusal) + repr(vars(refusal))


def test_a_refusal_with_no_sqlstate_is_named_by_its_class() -> None:
    with (
        pytest.raises(ValueError) as caught,
        values_withheld("a room", (_RefusedError, _UnnumberedError)),
    ):
        raise _UnnumberedError(SECRET)
    assert str(caught.value) == "a room holds a value the database refuses (_UnnumberedError)"
    assert SECRET not in _shown(caught.value)


def test_another_error_and_a_write_that_succeeds_pass_through() -> None:
    other = KeyError("room")
    with pytest.raises(KeyError) as caught, values_withheld("a room", _RefusedError):
        raise other
    assert caught.value is other
    with values_withheld("a room", _RefusedError):
        written = True
    assert written


def test_asyncpg_s_refusals_are_withheld() -> None:
    """asyncpg's DataError, its client's refusal of an argument and its
    server's class 22 (SQLSTATE), are withheld through the class."""
    asyncpg = pytest.importorskip("asyncpg")
    client = asyncpg.exceptions.DataError(
        f"invalid input for query argument $4: '{SECRET}\\ud800' (surrogates)"
    )
    server = asyncpg.exceptions.UntranslatableCharacterError("unsupported Unicode escape sequence")
    said = []
    for error in (client, server):
        with (
            pytest.raises(ValueError) as caught,
            values_withheld("a participant", asyncpg.exceptions.DataError, COLUMNS),
        ):
            raise error
        assert SECRET not in _shown(caught.value)
        said.append(str(caught.value))
    assert said == [
        "a participant's display_name holds a value the database refuses (22000)",
        "a participant holds a value the database refuses (22P05)",
    ]
