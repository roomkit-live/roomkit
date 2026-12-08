"""Wake word detector ABC: a local recognizer of phrases that open a session."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from roomkit.voice.audio_frame import AudioFrame


@dataclass(frozen=True)
class WakeWordDetection:
    """A phrase recognized in the audio given to a detector."""

    phrase: str
    """The configured phrase that was heard."""

    elapsed_ms: float
    """Audio from the start of the phrase to the end of the last frame processed."""

    confidence: float | None = None
    """Detector confidence, from 0 to 1, when measured."""


class WakeWordDetector(ABC):
    """A local recognizer of wake phrases, with independent state per stream.

    :class:`~roomkit.voice.wake.WakeWordListener` runs it on a thread of its
    own, so :meth:`process` may compute.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Detector name."""

    @abstractmethod
    def process(self, frame: AudioFrame, stream: str) -> WakeWordDetection | None:
        """Process one raw frame of the named stream, in the format of its source."""

    @abstractmethod
    def reset(self, stream: str) -> None:
        """Forget the named stream."""

    def close(self) -> None:  # noqa: B027  # a detector may hold nothing
        """Release the model."""
