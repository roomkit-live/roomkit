"""Functions of ``jsonschema`` run as copies, as a counted check runs them
(:mod:`~roomkit.tools._mcp_counted_validator`): the same code, some of the
names its module gives it bound to the check's own, with ``jsonschema`` left
as it is for the rest of the process.
"""

from __future__ import annotations

import types
from typing import Any


def copied(function: types.FunctionType, names: dict[str, Any]) -> types.FunctionType:
    """A copy of *function* whose module's *names* are those given, and which
    calls itself where *function* does, as the gatherings of what was
    evaluated do."""
    namespace = {**function.__globals__, **names}
    copy = types.FunctionType(
        function.__code__,
        namespace,
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )
    copy.__kwdefaults__ = function.__kwdefaults__
    namespace[function.__name__] = copy
    return copy
