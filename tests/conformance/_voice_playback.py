"""Paired local playback and detection-only denoising (§12.3.2)."""

from __future__ import annotations

import struct
from dataclasses import replace
from itertools import groupby
from typing import TYPE_CHECKING, Any

from roomkit.voice import AudioFrame
from roomkit.voice.pipeline import (
    AudioPipeline,
    AudioPipelineConfig,
    DenoisedVADProvider,
    MockDenoiserProvider,
    MockVADProvider,
    PlaybackDenoiserProvider,
    VADEvent,
    VADEventType,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from roomkit import RoomKit
    from tests.conformance._harness import Harness


def _block(sample: int) -> AudioFrame:
    return AudioFrame(struct.pack("<h", sample) * 320)


def _echo() -> list[tuple[AudioFrame, AudioFrame]]:
    x = 1
    values = []
    for _ in range(60 * 640):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        values.append((x >> 18) - 8192)
    capture = [0] * 960 + values[1::2]
    result = []
    for i in range(60):
        ref = AudioFrame(struct.pack("<640h", *values[640 * i : 640 * (i + 1)]), channels=2)
        mic = (
            AudioFrame(struct.pack("<320h", *capture[320 * i : 320 * (i + 1)]))
            if i < 57
            else _block(1200 + i - 57)
        )
        result.append((mic, ref))
    return result


def _energy(frame: AudioFrame) -> int:
    return sum(v * v for v in struct.unpack("<320h", frame.data))


async def playback(_kit: RoomKit, _harness: Harness, spec: Mapping[str, Any]) -> dict[str, Any]:
    reference = None
    provider = PlaybackDenoiserProvider(lambda frame, stream: reference)
    pipeline = AudioPipeline(AudioPipelineConfig(denoiser=provider))
    observed: list[int | bool] = []
    try:
        for action in spec["actions"]:
            kind = action["input"]
            stream = action["stream"]
            if kind == "release":
                pipeline.release_stream(stream)
            elif kind == "echo":
                before = after = 0
                for i, (mic, paired) in enumerate(_echo()):
                    reference = paired
                    out = pipeline.process_inbound_stream(stream, mic).frame
                    if 45 <= i < 55:
                        before += _energy(mic)
                        after += _energy(out)
                observed.append(after * 10 < before)
            else:
                reference = {
                    "silent": AudioFrame(bytes(1280), channels=2),
                    "mono": _block(1),
                    "missing": None,
                }[kind]
                data = pipeline.process_inbound_stream(
                    stream, _block(action.get("sample", 0))
                ).frame.data
                samples = set(struct.unpack("<320h", data))
                assert len(samples) == 1
                observed.append(samples.pop())
    finally:
        pipeline.close()
    return {"observed": observed}


class _Silence(MockDenoiserProvider):
    def process(self, frame: AudioFrame, stream: str) -> AudioFrame:
        return replace(frame, data=bytes(len(frame.data)))


async def detection_audio(
    _kit: RoomKit, _harness: Harness, spec: Mapping[str, Any]
) -> dict[str, Any]:
    samples = spec["samples"]
    if "segment_seconds" in spec:
        samples = samples * (50 * spec["segment_seconds"])
        vad = MockVADProvider(
            [None] * (len(samples) - 1)
            + [VADEvent(VADEventType.SPEECH_END, bytes(640 * len(samples)))]
        )
    else:
        vad = MockVADProvider(
            [None] * 3
            + [
                VADEvent(VADEventType.SPEECH_START, bytes(640)),
                VADEvent(VADEventType.SPEECH_END, bytes(1280)),
            ]
        )
    adapter = DenoisedVADProvider(vad, _Silence(), delay_ms=spec["delay_ms"])
    observed = []
    try:
        for value in samples:
            event = adapter.process(_block(value), "speech")
            if event and event.audio_bytes is not None:
                groups = groupby(struct.iter_unpack("<h", event.audio_bytes))
                observed.append([[v[0], len(list(g))] for v, g in groups])
        assert len(vad.frames) == len(samples) and all(f.data == bytes(640) for f in vad.frames)
    finally:
        adapter.close()
    return {"observed": observed}
