"""Deepgram Voice Agent provider (speech-to-speech).

For transcription alone, use `roomkit_providers.stt.deepgram`. The Voice
Agent implements the separate realtime speech-to-speech protocol.
"""

from roomkit.providers.deepgram.config import DeepgramAgentConfig
from roomkit.providers.deepgram.realtime import DeepgramAgentProvider

__all__ = ["DeepgramAgentConfig", "DeepgramAgentProvider"]
