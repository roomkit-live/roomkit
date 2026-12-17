"""A tool call's outcome, typed once where the handler returns (RFC §9.3, §21.4).

Every channel tells a served call from a refused, failed, blocked, unserved or
cancelled one through :class:`ToolOutcome`, instead of reading the failure out
of the result text, and the part the model reads is built from it in one place
(:meth:`ToolOutcome.as_part`), so ``is_error`` cannot be forgotten on one path.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from roomkit.models.tool_call import ToolCallVerdict
from roomkit.providers.ai.base import AIToolResultPart
from roomkit.tools.result import (
    ToolResult,
    VerdictReading,
    read_tool_call_verdict,
    unserved_tool_error,
)


class OutcomeKind(StrEnum):
    """How a tool call ended."""

    SERVED = "served"
    """A handler or an ON_TOOL_CALL hook answered it."""
    REFUSED = "refused"
    """A gate or the handler refused it, in words the model reads."""
    FAILED = "failed"
    """The handler, or what it handed the work to, raised."""
    BLOCKED = "blocked"
    """An ON_TOOL_CALL hook withheld the result."""
    UNSERVED = "unserved"
    """No handler served it, and no hook did."""
    CANCELLED = "cancelled"
    """It was cancelled or aborted before it answered."""


@dataclass(frozen=True)
class ToolOutcome:
    """One tool call's outcome: how it ended, and what each reader keeps of it."""

    kind: OutcomeKind
    result: ToolResult
    """What the model reads."""
    recorded: Any = None
    """The tool's own answer, when it differs from :attr:`result` (an evicted
    copy, a hook's reason): what the room's tool memory keeps, and what tells
    one answer from another."""
    structured: dict[str, Any] | None = None
    """The call's structured copy (MCP ``structuredContent``); a failure keeps none."""
    detail: str | None = None
    """What failed, for the log and the observers only, never the model (RFC §9.3)."""

    @property
    def failed(self) -> bool:
        """Whether the model reads the call as failed (``is_error``)."""
        return self.kind is not OutcomeKind.SERVED

    @property
    def answer(self) -> Any:
        """The tool's own answer: the recorded one, else the result."""
        return self.recorded if self.recorded is not None else self.result

    def as_part(
        self, tool_call_id: str, name: str, *, references: Iterable[str] = ()
    ) -> AIToolResultPart:
        """The part the model reads: the one place a call's result part is built."""
        return AIToolResultPart(
            tool_call_id=tool_call_id,
            name=name,
            result=self.result,
            structured_content=self.structured,
            is_error=self.failed,
            references=list(references),
            outcome=self.kind.value,
        )


_IN_TOOL_MEMORY = frozenset({OutcomeKind.SERVED, OutcomeKind.FAILED, OutcomeKind.BLOCKED})


def kept_in_tool_memory(outcome: str | None) -> bool:
    """Whether the room's tool memory keeps a call that ended *outcome*.

    The answers the tool gave: served, failed, or withheld by a hook, whose
    reason the model read. Not a refusal, which stands for no answer and
    would replace an earlier identical call's real one, nor a call nothing
    served or one cancelled. One rule for the live memory and for the one
    rebuilt from the stored rows (RFC §6.4); a row stored without an outcome
    ended served or failed, by its status, and is kept.
    """
    return outcome is None or outcome in _IN_TOOL_MEMORY


def read_outcome(reading: VerdictReading) -> OutcomeKind:
    """How a call ended, as ON_TOOL_CALL's verdict reads it."""
    if reading.blocked:
        return OutcomeKind.BLOCKED
    return OutcomeKind.SERVED if reading.served else OutcomeKind.UNSERVED


def judged_outcome(
    name: str,
    verdict: ToolCallVerdict | None,
    served: ToolResult | None,
    *,
    recorded: ToolResult | None = None,
    structured: dict[str, Any] | None = None,
) -> ToolOutcome:
    """Project the hook verdict onto the handler's answer before delivery (§9.3).

    Blocking and replacement cover images and the structured copy too. Only
    the caller owns the report claim and the destination's result bound.
    """
    reading = read_tool_call_verdict(name, verdict, served)
    kind = read_outcome(reading)
    if kind is OutcomeKind.UNSERVED:
        detail = verdict.error_detail if verdict is not None else None
        return ToolOutcome(kind, unserved_tool_error(name), detail=detail)
    if kind is OutcomeKind.BLOCKED:
        return ToolOutcome(kind, reading.result, recorded=reading.result)
    if verdict is not None and verdict.replaces_structured:
        structured = verdict.structured_content
    original = reading.result if reading.replaced else recorded
    return ToolOutcome(kind, reading.result, recorded=original, structured=structured)
