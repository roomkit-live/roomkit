"""Select local frames before scheduling expensive vision work."""

from dataclasses import dataclass
from enum import StrEnum

__all__ = ["FrameSelection", "FrameTrigger"]


class FrameTrigger(StrEnum):
    """Event asking the local pipeline to select a frame."""

    SPEECH = "speech"
    ACTION = "action"
    REQUEST = "request"
    CHANGE = "change"


@dataclass(frozen=True, slots=True, kw_only=True)
class FrameSelection:
    """Opt into significant changes only when the host wants active monitoring."""

    on_speech_start: bool = True
    after_tool_action: bool = True
    on_request: bool = True
    on_change: bool = False

    def accepts(self, trigger: FrameTrigger | str) -> bool:
        """The source or a video filter determines which changes are significant."""
        return {
            "speech": self.on_speech_start,
            "action": self.after_tool_action,
            "request": self.on_request,
            "change": self.on_change,
        }[FrameTrigger(trigger)]
