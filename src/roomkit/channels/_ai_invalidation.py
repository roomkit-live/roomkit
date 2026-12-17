"""Turn-local invalidation of model-facing observations (RFC §6.4)."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

from roomkit.providers.ai.base import AIContext, AIToolResultPart
from roomkit.tools.concurrency import ExclusiveToolGroup, ToolConcurrency

_STALE = "[stale_tool_result] State changed. Read again before relying on this observation."


def invalidation_policy(
    mapping: Mapping[str, Collection[str]] | None,
) -> dict[str, frozenset[str]]:
    """Freeze the host configuration. Empty target sets have no effect."""
    policy = {}
    for writer, reads in (mapping or {}).items():
        if (
            not isinstance(writer, str)
            or not writer
            or isinstance(reads, (str, bytes))
            or not isinstance(reads, Collection)
            or any(not isinstance(name, str) or not name for name in reads)
        ):
            raise ValueError("tool_invalidation maps writer names to collections of read names")
        if reads:
            policy[writer] = frozenset(reads)
    return policy


def _ordered_after(reader: int, writer: int, modes: list[ToolConcurrency | None]) -> bool:
    """Only the scheduler can establish order within a batch."""
    if reader <= writer:
        return False
    mode = modes[writer]
    if isinstance(mode, ExclusiveToolGroup) and modes[reader] is mode:
        return True
    return "sequential" in modes[writer : reader + 1]


@dataclass(frozen=True, slots=True)
class _Read:
    position: int
    call_id: str
    name: str


class Observations:
    """Record positions, never payloads. Compaction may copy the parts, and
    the next round may reuse a call id. Local results follow provider answers.
    """

    def __init__(self) -> None:
        self._rounds: list[list[_Read]] = []

    def record(
        self,
        context: AIContext,
        results: list[AIToolResultPart],
        policy: dict[str, frozenset[str]],
        concurrency: dict[str, ToolConcurrency],
    ) -> None:
        """Replace payloads on replay copies without editing hook or event data."""
        reads = [
            _Read(i - len(results), r.tool_call_id, r.name)
            for i, r in enumerate(results)
            if r.outcome == "served" and any(r.name in targets for targets in policy.values())
        ]
        self._rounds.append(reads)
        writers = [
            (i, policy[r.name])
            for i, r in enumerate(results)
            if r.outcome == "served" and r.name in policy
        ]
        if not writers:
            return
        modes = [concurrency.get(r.name) for r in results]
        messages = context.messages
        rounds = reversed(self._rounds)
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if message.role != "tool":
                continue
            group = next(rounds, None)
            content = message.content
            if group is None or isinstance(content, str):
                break
            revised = list(content)
            for read in group:
                if len(content) < -read.position:
                    return
                part = content[read.position]
                if not isinstance(part, AIToolResultPart) or (
                    part.tool_call_id != read.call_id or part.name != read.name
                ):
                    return
                i = len(results) + read.position
                if any(
                    read.name in targets
                    and (group is not reads or (i != j and not _ordered_after(i, j, modes)))
                    for j, targets in writers
                ):
                    revised[read.position] = part.model_copy(
                        update={"result": _STALE, "structured_content": None}
                    )
            if revised != content:
                messages[index] = message.model_copy(update={"content": revised})
