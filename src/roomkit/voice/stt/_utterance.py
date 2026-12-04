"""Group stable transcript segments when the recognizer marks its speech boundaries."""

from __future__ import annotations

from dataclasses import replace

from roomkit.voice.base import SpeakerSegment, TranscriptionResult


class Utterance:
    """One stream's pending segments. A new stream starts with an empty buffer."""

    def __init__(self) -> None:
        self._segments: list[TranscriptionResult] = []

    def receive(self, result: TranscriptionResult) -> TranscriptionResult:
        if result.text.strip() and (result.is_final or result.is_speech_end):
            self._segments.append(result)
        if not result.is_speech_end:
            # Stable words can inform interruption before the utterance is complete.
            return replace(result, is_final=False) if result.is_final else result
        segments, self._segments = self._segments, []
        if not segments:
            return result
        return replace(
            segments[-1],
            text=" ".join(segment.text.strip() for segment in segments),
            is_final=True,
            is_speech_start=result.is_speech_start,
            is_speech_end=True,
            words=[word for segment in segments for word in segment.words],
            segments=_speaker_runs(segments),
        )


def _speaker_runs(parts: list[TranscriptionResult]) -> list[SpeakerSegment]:
    if not any(part.segments for part in parts):
        return []
    runs: list[SpeakerSegment] = []
    for part in parts:
        for segment in part.segments or [SpeakerSegment(None, part.text.strip())]:
            if runs and runs[-1].speaker == segment.speaker:
                previous = runs[-1]
                runs[-1] = replace(
                    previous, text=f"{previous.text} {segment.text}", end_ms=segment.end_ms
                )
            else:
                runs.append(segment)
    return runs
