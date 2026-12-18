"""Optional progress-sensitive guard for local tool rounds (RFC §6.4)."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from roomkit.providers.ai.base import AITool, AIToolResultPart
    from roomkit.tools._turn_calls import AnnouncedCall

logger = logging.getLogger("roomkit.tools")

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


def answer_digest(answer: Any) -> str:
    """What tells two answers apart once the model reads a shortened copy,
    which names its own call."""
    if not isinstance(answer, str):
        answer = json.dumps([part.model_dump() for part in answer], sort_keys=True, default=str)
    return hashlib.blake2b(answer.encode("utf-8", "replace"), digest_size=16).hexdigest()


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
        if not entries or any(map(self._waited, entries, parts)):
            self.reset()
            return False
        keys = [repeat_key(p.name, _ran_with(e)) for e, p in zip(entries, parts, strict=True)]
        self._changes = {k: self._changes[k] for k in keys if k is not None and k in self._changes}
        signature = _round_signature(keys, entries, parts)
        same = signature is not None and signature == self._previous
        self._count = self._count + 1 if same else 1
        self._previous = signature
        if self._count == 3:
            _warn_last_text(entries, parts)
        return self._count >= 8

    def _waited(self, entry: AnnouncedCall, part: AIToolResultPart) -> bool:
        """Whether the host classifies this served call as a wait. A predicate
        that raises has not said so: the call counts as ordinary activity."""
        if self._is_wait is None or part.outcome != "served":
            return False
        try:
            return bool(self._is_wait(part.name, _ran_with(entry), entry.elapsed))
        except Exception:
            logger.warning("is_wait failed for tool %s", part.name, exc_info=True)
            return False


def _ran_with(entry: AnnouncedCall) -> dict[str, Any]:
    arguments: dict[str, Any] = (
        entry.arguments if entry.arguments is not None else entry.call.arguments
    )
    return arguments


def _round_signature(
    keys: list[tuple[str, str] | None], entries: list[AnnouncedCall], parts: list[AIToolResultPart]
) -> bytes | None:
    """One comparable value for the round, call ids left out. ``None`` when an
    answer cannot be written down: that round is like no other."""
    digest = hashlib.blake2b(digest_size=16)
    try:
        for key, entry, part in zip(keys, entries, parts, strict=True):
            result = part.model_dump(include={"outcome", "result", "structured_content"})
            if entry.shortened is not None:
                result["result"] = entry.shortened
            row = json.dumps([key, entry.json_result, result], sort_keys=True, default=str)
            digest.update(row.encode("utf-8", "replace"))
    except (TypeError, ValueError):
        return None
    return digest.digest()


def _warn_last_text(entries: list[AnnouncedCall], parts: list[AIToolResultPart]) -> None:
    """Tell the model once, on the round's last plain text result."""
    for index in reversed(range(len(parts))):
        part = parts[index]
        if (
            isinstance(part.result, str)
            and not entries[index].json_result
            and part.structured_content is None
        ):
            parts[index] = part.model_copy(update={"result": part.result + _WARNING})
            return
