"""A ducking provider that lowers nothing, for tests and examples."""

from __future__ import annotations

from typing import Any

from roomkit.voice.focus.base import DuckingProvider


class MockDuckingProvider(DuckingProvider):
    """Records each call it receives, and raises where it is told to.

    ``calls`` lists them in order: ``("lower", level_db, fade_ms)``,
    ``("restore", fade_ms)`` and ``("close",)``.
    """

    def __init__(self, *, fail_lower: bool = False, fail_restore: bool = False) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.fail_lower = fail_lower
        """When true, ``lower`` raises: the others stay at their level."""
        self.fail_restore = fail_restore
        """When true, ``restore`` raises."""

    async def lower(self, level_db: float, fade_ms: int) -> None:
        self.calls.append(("lower", level_db, fade_ms))
        if self.fail_lower:
            raise RuntimeError("mock lowering refused")

    async def restore(self, fade_ms: int) -> None:
        self.calls.append(("restore", fade_ms))
        if self.fail_restore:
            raise RuntimeError("mock restoring refused")

    async def close(self) -> None:
        self.calls.append(("close",))
