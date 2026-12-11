"""Audio focus — the other applications lowered while a voice session lasts (RFC §12.13)."""

from __future__ import annotations

from roomkit.voice.focus.base import AudioFocus, AudioFocusConfig, DuckingProvider
from roomkit.voice.focus.mock import MockDuckingProvider

__all__ = [
    "AudioFocus",
    "AudioFocusConfig",
    "DuckingProvider",
    "MockDuckingProvider",
]
