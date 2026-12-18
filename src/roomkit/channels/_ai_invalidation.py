"""Turn-local invalidation of model-facing observations (RFC §6.4)."""

from __future__ import annotations

from dataclasses import dataclass

from roomkit.providers.ai.base import AIContext, AIToolResultPart
from roomkit.tools._execution import STALE_TOOL_RESULT, ToolSchedule, ordered_after
from roomkit.tools.concurrency import ToolConcurrency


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
        schedule: ToolSchedule,
        barriers: set[int],
    ) -> None:
        """Replace payloads on replay copies without editing hook or event data."""
        policy = schedule.invalidation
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
        modes: list[ToolConcurrency | None] = [
            "sequential" if i in barriers else schedule.concurrency.get(r.name)
            for i, r in enumerate(results)
        ]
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
                    and (group is not reads or (i != j and not ordered_after(i, j, modes)))
                    for j, targets in writers
                ):
                    revised[read.position] = part.model_copy(
                        update={"result": STALE_TOOL_RESULT, "structured_content": None}
                    )
            if revised != content:
                messages[index] = message.model_copy(update={"content": revised})
