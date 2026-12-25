"""Exercise streaming recognition and confirmed text (RFC §§12.2, 12.4.1)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from typing import TYPE_CHECKING, Any

from roomkit.voice import (
    AudioChunk,
    AudioFrame,
    DuplexPlayback,
    DuplexTurn,
    STTProvider,
    TranscriptCursor,
    TranscriptionResult,
)

if TYPE_CHECKING:
    from roomkit import RoomKit
    from roomkit.models.event import AudioContent
    from tests.conformance._harness import Harness


class _BatchRecognizer(STTProvider):
    def __init__(self, reply: Mapping[str, Any]) -> None:
        self.reply = TranscriptionResult(**reply)

    @property
    def supports_language_override(self) -> bool:
        return True

    async def transcribe(
        self, audio: AudioContent | AudioChunk | AudioFrame, *, language: str | None = None
    ) -> TranscriptionResult:
        return self.reply


async def transcribe_stream(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    recognizer = _BatchRecognizer(spec["reply"])

    async def audio() -> AsyncIterator[AudioChunk]:
        yield AudioChunk(data=bytes(640))

    results = [
        result
        async for result in recognizer.transcribe_stream(audio(), language=spec.get("language"))
    ]
    return {
        "languages": [result.language for result in results if result.is_final],
        "results": [
            {"is_final": result.is_final, "is_speech_end": result.is_speech_end}
            for result in results
        ],
    }


async def committed_deltas(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    cursors: dict[str, TranscriptCursor] = {}
    deltas: list[str | None] = []
    for update in spec["hypotheses"]:
        key = update.get("stream", "main")
        if key not in cursors:
            cursors[key] = TranscriptCursor()
        try:
            delta = cursors[key].advance(
                update["text"],
                stable_prefix=update.get("stable_prefix"),
                is_final=update.get("is_final", False),
            )
        except ValueError:
            deltas.append(None)
        else:
            deltas.append(delta)
    return {"deltas": deltas}


async def duplex_turn(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    turn = DuplexTurn()
    return {
        "cuts": [
            turn.observe(u["decision"], u.get("candidate", ""), u.get("is_final", False))
            for u in spec["updates"]
        ]
    }


async def played_prefix(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    playback = DuplexPlayback(spec["text"])
    return {
        "accepted": [playback.mark(m["prefix"], m["end_ms"]) for m in spec["marks"]],
        "heard": [playback.heard(ms) for ms in spec["played_ms"]],
    }
