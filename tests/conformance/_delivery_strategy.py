"""The kit's own delivery strategy, a ``deliver`` call's own one, and the
scripted strategy (RFC §22.1, §22.2).

roomkit-specs ``conformance/README.md`` ("Setup", ``kit.delivery_strategy``;
"Calls", ``deliver``): the implementation's strategy its ``kind`` names,
built with ``buffer_ms``, ``playback_timeout_ms`` and ``separator``, or the
runner's own scripted strategy, which delivers each request as ``Immediate``
does, then returns no outcome.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from roomkit import DeliveryContext, DeliveryStrategy, Immediate, Queued, WaitForIdle

_BOUNDS = (("buffer_ms", "buffer"), ("playback_timeout_ms", "playback_timeout"))
STRATEGY_MEMBERS = {"kind", "buffer_ms", "playback_timeout_ms", "separator"}
"""The members of ``setup.kit.delivery_strategy``."""
CALL_MEMBERS = ("buffer_ms", "playback_timeout_ms", "separator")
"""What a ``deliver`` call builds its own strategy with, beside ``strategy``."""


class ScriptedStrategy(DeliveryStrategy):
    """A custom strategy (RFC §22.1): it delivers the request as
    :class:`Immediate` does, then returns no outcome."""

    async def deliver(self, ctx: DeliveryContext) -> None:
        await Immediate().deliver(ctx)


def _built_in(kind: str, spec: Mapping[str, Any]) -> DeliveryStrategy:
    """The implementation's strategy *kind* names, built with *spec*'s
    bounds and separator, each the default when absent."""
    bounds = {name: spec[key] / 1000 for key, name in _BOUNDS if key in spec}
    if kind == "queued":
        separator = {"separator": spec["separator"]} if "separator" in spec else {}
        return Queued(**bounds, **separator)
    if kind == "wait_for_idle":
        return WaitForIdle(**bounds)
    raise ValueError(f"{kind}: no strategy built with bounds")


def kit_strategy(kit: Mapping[str, Any]) -> dict[str, Any]:
    """The kit's ``delivery_strategy`` keyword a scenario's ``setup.kit`` names."""
    if "delivery_strategy" not in kit:
        return {}
    spec = kit["delivery_strategy"]
    if spec["kind"] == "scripted":
        return {"delivery_strategy": ScriptedStrategy()}
    return {"delivery_strategy": _built_in(spec["kind"], spec)}


def call_strategy(spec: Mapping[str, Any]) -> DeliveryStrategy | str | None:
    """What a ``deliver`` call passes as its strategy: the name it gives, or,
    with bounds or a separator, a strategy of its own built with them."""
    named = spec.get("strategy")
    if named not in ("wait_for_idle", "queued") or not any(key in spec for key in CALL_MEMBERS):
        return named
    return _built_in(named, spec)
