"""When a voice channel ends a session by itself (RFC §12.2)."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from enum import StrEnum, unique


@unique
class SessionEndReason(StrEnum):
    """Why the framework ended a voice session that nobody hung up."""

    SILENCE = "silence"
    """Nobody spoke for ``silence_seconds``."""

    UNANSWERED = "unanswered"
    """The assistant answered nothing for ``unanswered_seconds``."""

    MAX_DURATION = "max_duration"
    """The session reached ``max_duration_seconds``."""

    HANG_UP = "hang_up"
    """The channel's ``hang_up()`` was called."""


@dataclass(frozen=True)
class SessionEnding:
    """The conditions on which a voice channel ends a session by itself.

    Each is off when ``None``. Silence is not counted while the assistant
    speaks or prepares its answer, while a tool, a delegation or a task
    delegated from the room runs, nor while the session is paused or
    reconnects.

    Attributes:
        silence_seconds: End once nobody has spoken for this long.
        unanswered_seconds: End once the assistant has neither spoken nor
            worked for this long, though speech is heard: a song or a
            television holds no session open. It also ends the session of a
            person who speaks longer than this without an answer.
        max_duration_seconds: End this long after the session started,
            whatever is happening.
    """

    silence_seconds: float | None = None
    unanswered_seconds: float | None = None
    max_duration_seconds: float | None = None

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if value is not None and not (math.isfinite(value) and value > 0):
                raise ValueError(f"{field.name} must be positive and finite")
