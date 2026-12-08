"""Script and observe standalone voice activity through the public pipeline."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from roomkit.voice.pipeline.vad import MockVADProvider, VADEvent, VADEventType

if TYPE_CHECKING:
    from collections.abc import Mapping

    from roomkit.voice import VoiceSession
    from roomkit.voice.pipeline import AudioPipeline


def scripted_vad(events: list[Mapping[str, Any] | None]) -> MockVADProvider:
    observations: list[VADEvent | None] = []
    for entry in events:
        if entry is None:
            observations.append(None)
            continue
        fields = dict(entry)
        kind = VADEventType(fields.pop("type"))
        if "audio_bytes" in fields:
            fields["audio_bytes"] = base64.b64decode(fields["audio_bytes"], validate=True)
        observations.append(VADEvent(type=kind, **fields))
    return MockVADProvider(events=observations)


def event_record(observation: VADEvent | None) -> dict[str, Any] | None:
    if observation is None:
        return None
    fields: dict[str, Any] = {"type": observation.type.value}
    for key in ("confidence", "duration_ms", "level_db"):
        if (value := getattr(observation, key)) is not None:
            fields[key] = value
    if observation.audio_bytes is not None:
        fields["audio_bytes"] = base64.b64encode(observation.audio_bytes).decode()
    return fields


def observe_speech(pipeline: AudioPipeline, *, worker: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    home = asyncio.get_running_loop()

    def record(session: VoiceSession, kind: str, **fields: Any) -> None:
        row = {"session": session.id, "kind": kind, **fields}
        if worker:
            try:
                row["on_session_runtime"] = asyncio.get_running_loop() is home
            except RuntimeError:
                row["on_session_runtime"] = False
        rows.append(row)

    pipeline.on_vad_event(lambda s, event: record(s, "vad", event=event_record(event)))
    pipeline.on_speech_frame(
        lambda s, f: record(s, "speech_frame", data=base64.b64encode(f.data).decode())
    )
    pipeline.on_speech_end(
        lambda s, audio: record(s, "speech_end", data=base64.b64encode(audio).decode())
    )
    pipeline.on_speaker_change(
        lambda s, result: record(s, "speaker_change", result=asdict(result))
    )
    pipeline.on_processed_frame(
        lambda s, f: record(s, "processed", data=base64.b64encode(f.data).decode())
    )
    return rows
