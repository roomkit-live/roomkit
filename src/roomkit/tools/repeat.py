"""Optional progress-sensitive guard for local tool rounds (RFC §6.4)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from roomkit.providers.ai.base import AITool, AIToolResultPart
    from roomkit.tools._turn_calls import AnnouncedCall

_WARNING = (
    "\n\n[The last three tool rounds returned the same results. Check whether you have "
    "enough information, try a different approach or wait for a pending event.]"
)
STOP_NUDGE = (
    "Eight consecutive tool rounds returned unchanged results. Finish this turn without more "
    "tools. Summarize what you verified and what is still pending."
)


class ToolRepeatPolicy(StrEnum):
    """Guard individual calls by default, or compare consecutive complete rounds."""

    PER_CALL = "per_call"
    CONSECUTIVE_ROUNDS = "consecutive_rounds"


@dataclass(frozen=True, slots=True)
class ConsecutiveRounds:
    """Compare rounds with a host predicate for successful waits.

    The synchronous predicate receives the tool name, effective arguments
    and elapsed seconds. Returning true for a served call resets the streak
    for the entire round. Use ToolRepeatPolicy.CONSECUTIVE_ROUNDS when no
    tool needs this exemption.
    """

    is_wait: Callable[[str, dict[str, Any], float], bool]

    def __post_init__(self) -> None:
        if not callable(self.is_wait):
            raise ValueError("is_wait must be callable")


def repeat_key(name: str, arguments: dict[str, Any]) -> tuple[str, str] | None:
    """Canonical arguments shared by both repeat policies."""
    try:
        return (name, json.dumps(arguments or {}, sort_keys=True, default=str))
    except (TypeError, ValueError):
        return None


class RoundGuard:
    """One turn's previous fingerprint and consecutive mutation attempts."""

    def __init__(
        self, policy: ToolRepeatPolicy | ConsecutiveRounds, tools: list[AITool] | None
    ) -> None:
        self._mutations = {tool.name for tool in tools or () if tool.changes_state}
        self._is_wait = policy.is_wait if isinstance(policy, ConsecutiveRounds) else None
        self._changes: dict[tuple[str, str], int] = {}
        self._previous: bytes | None = None
        self._count = 0

    def reset(self) -> None:
        self._previous = None
        self._count = 0
        self._changes.clear()

    def repeated_change(self, key: tuple[str, str]) -> str | None:
        if key[0] not in self._mutations:
            return None
        self._changes[key] = count = self._changes.get(key, 0) + 1
        if count < 3:
            return None
        return (
            f"Repeated change '{key[0]}' skipped. Verify the previous result "
            "before taking another action."
        )

    def observe(self, entries: list[AnnouncedCall], parts: list[AIToolResultPart]) -> bool:
        """Annotate only a model-facing copy. Return whether to force an answer."""
        if not entries:
            self.reset()
            return False
        digest = hashlib.blake2b(digest_size=16)
        changes = {}
        for entry, part in zip(entries, parts, strict=True):
            args = entry.arguments if entry.arguments is not None else entry.call.arguments
            if (
                part.outcome == "served"
                and self._is_wait is not None
                and self._is_wait(part.name, args, entry.elapsed)
            ):
                self.reset()
                return False
            key = repeat_key(part.name, args)
            if key is not None and key in self._changes:
                changes[key] = self._changes[key]
            result = part.model_dump(
                mode="json", include={"outcome", "result", "structured_content"}
            )
            digest.update(json.dumps([key, entry.json_result, result], sort_keys=True).encode())
        self._changes = changes
        signature = digest.digest()
        self._count = self._count + 1 if self._previous == signature else 1
        self._previous = signature
        if self._count == 3:
            for index in reversed(range(len(parts))):
                part = parts[index]
                if (
                    isinstance(part.result, str)
                    and not entries[index].json_result
                    and part.structured_content is None
                ):
                    parts[index] = part.model_copy(update={"result": part.result + _WARNING})
                    break
        return self._count >= 8
