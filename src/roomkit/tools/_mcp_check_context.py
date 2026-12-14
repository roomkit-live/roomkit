"""What a failed ``anyOf`` or ``oneOf`` keeps of its branches' errors, as a
counted check runs them
(:mod:`~roomkit.tools._mcp_counted_validator`).

``jsonschema`` keeps every error of every branch such a keyword tried, as the
context of the one error it writes: a branch applied to a large array may
write hundreds of thousands, and the check held them all, gigabytes, until
it ended (RMK-2616). Of a context, the error shown reads two errors only:
``best_match`` takes the two least by ``relevance`` and goes on into the
first unless both rate the same. So these keywords, the same code as
``jsonschema``'s, apply each branch as it does, and write each error as it
does, counted the same, but keep of them those two alone, in the order
``best_match`` finds them: the error shown is the same, and what a check
holds no longer grows with the errors it writes. Draft 3's ``type`` keeps
a context too, and is left as it is: Draft 3 is not read (RK-21.2-062).

``jsonschema`` comes with the ``mcp`` extra: imported where it is used.
"""

from __future__ import annotations

from typing import Any

_READ = 2
"""How many errors of a context ``best_match`` reads."""


class _MostRelevant:
    """The errors of a context ``best_match`` reads, kept as they come: the
    least by ``relevance``, the first written among those that rate the
    same, as ``heapq.nsmallest`` finds them. A keyword reads its branches'
    errors itself, in its own frame: a loop here would add one to each level
    of a result a union nests, which the stack bounds."""

    def __init__(self) -> None:
        from jsonschema.exceptions import relevance

        self._relevance = relevance
        self._kept: list[tuple[Any, Any]] = []

    def keep(self, error: Any) -> None:
        key = self._relevance(error)
        if len(self._kept) == _READ and not key < self._kept[-1][0]:
            return
        self._kept.append((key, error))
        # A stable sort: of errors that rate the same, the first written leads.
        self._kept.sort(key=lambda kept: kept[0])
        del self._kept[_READ:]

    @property
    def errors(self) -> list[Any]:
        return [error for _, error in self._kept]


def any_of(validator: Any, any_of: Any, instance: Any, schema: Any) -> Any:
    """``jsonschema``'s ``anyOf``, keeping of its context what is read."""
    from jsonschema.exceptions import ValidationError

    context = _MostRelevant()
    for index, subschema in enumerate(any_of):
        failed = False
        for error in validator.descend(instance, subschema, schema_path=index):
            failed = True
            context.keep(error)
        if not failed:
            break
    else:
        yield ValidationError(
            f"{instance!r} is not valid under any of the given schemas",
            context=context.errors,
        )


def one_of(validator: Any, one_of: Any, instance: Any, schema: Any) -> Any:
    """``jsonschema``'s ``oneOf``, keeping of its context what is read."""
    from jsonschema.exceptions import ValidationError

    subschemas = enumerate(one_of)
    context = _MostRelevant()
    for index, subschema in subschemas:
        failed = False
        for error in validator.descend(instance, subschema, schema_path=index):
            failed = True
            context.keep(error)
        if not failed:
            first_valid = subschema
            break
    else:
        yield ValidationError(
            f"{instance!r} is not valid under any of the given schemas",
            context=context.errors,
        )

    more_valid = [
        each for _, each in subschemas if validator.evolve(schema=each).is_valid(instance)
    ]
    if more_valid:
        more_valid.append(first_valid)
        reprs = ", ".join(repr(schema) for schema in more_valid)
        yield ValidationError(f"{instance!r} is valid under each of {reprs}")


def keeping_what_is_read(function: Any) -> Any:
    """*function*, a keyword of ``jsonschema``, as this module runs it where
    it keeps a context; *function* itself otherwise."""
    from jsonschema import _keywords

    return {_keywords.anyOf: any_of, _keywords.oneOf: one_of}.get(function, function)
