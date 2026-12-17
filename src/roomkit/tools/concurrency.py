"""Local tool scheduling in an AI channel's model round (RFC §6.4)."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Mapping
from typing import Literal

from roomkit.tools._turn_calls import AnnouncedCall


class ExclusiveToolGroup:
    """One shared resource on one event loop.

    Give the same instance to all tools that need mutually exclusive access,
    even on different channels. Each instance has its own non-reentrant lock.
    """

    __slots__ = ("_lock",)

    def __init__(self) -> None:
        self._lock = asyncio.Lock()


ToolConcurrency = Literal["parallel", "sequential"] | ExclusiveToolGroup


def tool_concurrency_policy(
    policy: Mapping[str, ToolConcurrency] | None,
) -> dict[str, ToolConcurrency]:
    """Copy the host mapping while preserving each shared group by identity."""
    policies = dict(policy or {})
    for name, mode in policies.items():
        if not isinstance(mode, ExclusiveToolGroup) and mode not in ("parallel", "sequential"):
            raise ValueError(f"Invalid tool concurrency for {name!r}: {mode!r}")
    return policies


def tool_batches(
    entries: list[AnnouncedCall], policy: Mapping[str, ToolConcurrency]
) -> Iterator[list[AnnouncedCall]]:
    """A sequential call runs alone between two concurrent batches."""
    start = 0
    for i, entry in enumerate(entries):
        if policy.get(entry.call.name) == "sequential":
            if start < i:
                yield entries[start:i]
            yield [entry]
            start = i + 1
    if start < len(entries):
        yield entries[start:] if start else entries
