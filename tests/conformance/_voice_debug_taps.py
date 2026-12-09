"""Read diagnostic WAVs written by the standalone audio pipeline."""

from __future__ import annotations

import base64
import struct
import wave
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
from unittest import TestCase

from roomkit.voice import AudioFrame, VoiceSession
from roomkit.voice.pipeline import (
    AudioFormat,
    AudioPipeline,
    AudioPipelineConfig,
    AudioPipelineContract,
    AudioPostProcessor,
)
from roomkit.voice.pipeline.debug_taps import PipelineDebugTaps
from tests.conformance._voice_capture_speech import scripted_vad

if TYPE_CHECKING:
    from collections.abc import Mapping

    from roomkit import RoomKit
    from tests.conformance._harness import Harness


async def debug_takes(_kit: RoomKit, _harness: Harness, spec: Mapping[str, Any]) -> dict[str, Any]:
    first, *later = spec["takes"]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "take_01_raw.wav"
        taps = PipelineDebugTaps(output_dir=directory, stages=["raw"])
        processed = [_take(taps, first)]
        original = path.read_bytes()
        with TestCase().assertLogs("roomkit.voice.pipeline.debug_taps", level="WARNING") as logs:
            processed.extend(_take(taps, sample) for sample in later)
        return {
            "first_wav_preserved": original.startswith(b"RIFF") and path.read_bytes() == original,
            "collision_reported": any(str(path) in record.getMessage() for record in logs.records),
            "processed_samples": processed,
        }


def _take(taps: PipelineDebugTaps, sample: int) -> int:
    session = VoiceSession(id="take", room_id="room", participant_id="caller", channel_id="voice")
    pipeline = AudioPipeline(AudioPipelineConfig(debug_taps=taps))
    try:
        pipeline.on_session_active(session)
        frame = AudioFrame(data=struct.pack("<h", sample), sample_rate=16000)
        result = pipeline.process_inbound_stream(session.id, frame)
        return struct.unpack("<h", result.frame.data)[0]
    finally:
        pipeline.close()


async def transport_taps(
    _kit: RoomKit, _harness: Harness, spec: Mapping[str, Any]
) -> dict[str, Any]:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        taps = PipelineDebugTaps(
            output_dir=directory, stages=["transport_raw", "raw", "aec_reference"]
        )
        session = VoiceSession(
            id="call", room_id="room", participant_id="caller", channel_id="voice"
        )
        pipeline = AudioPipeline(AudioPipelineConfig(debug_taps=taps))
        marker = _pcm(999)
        try:
            pipeline.debug_tap(session.id, "transport_raw", marker)
            pipeline.on_session_active(session)
            pipeline.debug_tap(session.id, "transport_raw", AudioFrame(data=b"", sample_rate=8000))
            pipeline.debug_tap(session.id, "post_agc", marker)
            before = sorted(p.name for p in root.iterdir())
            for microphone, reference, processed in spec["blocks"]:
                pipeline.debug_tap(session.id, "transport_raw", _pcm(microphone))
                pipeline.debug_tap(session.id, "aec_reference", _pcm(reference))
                pipeline.process_inbound_stream(session.id, _pcm(processed))
            pipeline.on_session_ended(session)
            pipeline.debug_tap(session.id, "aec_reference", marker)
        finally:
            pipeline.close()
        return _tracks(root, before)


async def vad_segment_taps(
    _kit: RoomKit, _harness: Harness, spec: Mapping[str, Any]
) -> dict[str, Any]:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        taps = PipelineDebugTaps(output_dir=directory, stages=["post_vad_speech"])
        pipeline = AudioPipeline(
            AudioPipelineConfig(vad=scripted_vad(spec["vad"]), debug_taps=taps)
        )
        session = VoiceSession(
            id="call", room_id="room", participant_id="caller", channel_id="voice"
        )
        try:
            pipeline.on_session_active(session)
            before = sorted(p.name for p in root.iterdir())
            for _ in spec["vad"]:
                pipeline.process_inbound_stream(session.id, _pcm(999))
            pipeline.on_session_ended(session)
            return _tracks(root, before)
        finally:
            pipeline.close()


def _tracks(root: Path, before: list[str]) -> dict[str, Any]:
    paths = sorted(root.iterdir())
    tracks = {}
    rates = []
    for path in paths:
        with wave.open(str(path), "rb") as wav:
            rates.append(wav.getframerate())
            tracks[path.stem.removeprefix("call_")] = [
                sample for (sample,) in struct.iter_unpack("<h", wav.readframes(wav.getnframes()))
            ]
    return {
        "files_before_audio": before,
        "files": [p.name for p in paths],
        "tracks": tracks,
        "rates_hz": rates,
    }


def _pcm(sample: int) -> AudioFrame:
    return AudioFrame(data=struct.pack("<h", sample), sample_rate=8000)


class _HalfGain(AudioPostProcessor):
    name = "half_gain"

    def process(self, frame: AudioFrame, stream: str) -> AudioFrame:
        return replace(
            frame,
            data=b"".join(
                struct.pack("<h", int(sample / 2))
                for (sample,) in struct.iter_unpack("<h", frame.data)
            ),
        )


async def outbound_taps(
    _kit: RoomKit, _harness: Harness, spec: Mapping[str, Any]
) -> dict[str, Any]:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        config = AudioPipelineConfig(
            debug_taps=PipelineDebugTaps(
                output_dir=directory, stages=["outbound_raw", "outbound_final"]
            ),
            postprocessors=[_HalfGain()],
            contract=AudioPipelineContract(
                transport_outbound_format=AudioFormat(sample_rate=16000)
            ),
        )
        pipeline = AudioPipeline(config)
        session = VoiceSession(
            id="call", room_id="room", participant_id="caller", channel_id="voice"
        )
        try:
            pipeline.on_session_active(session)
            before = sorted(p.name for p in root.iterdir())
            for sample in spec["samples"]:
                output = pipeline.process_outbound(session, _pcm(sample))
            pipeline.on_session_ended(session)
            return {**_tracks(root, before), "returned_rate_hz": output.sample_rate}
        finally:
            pipeline.close()


async def diagnostic_pcm8(
    _kit: RoomKit, _harness: Harness, spec: Mapping[str, Any]
) -> dict[str, Any]:
    encoded = spec["audio_bytes"]
    frame = AudioFrame(
        data=base64.b64decode(encoded, validate=True),
        sample_rate=8000,
        channels=2,
        sample_width=1,
    )
    with TemporaryDirectory() as directory:
        pipeline = AudioPipeline(
            AudioPipelineConfig(
                debug_taps=PipelineDebugTaps(
                    output_dir=directory, stages=["raw", "post_vad_speech", "outbound_final"]
                ),
                vad=scripted_vad([{"type": "speech_end", "audio_bytes": encoded}]),
            )
        )
        session = VoiceSession(
            id="call", room_id="room", participant_id="caller", channel_id="voice"
        )
        try:
            pipeline.on_session_active(session)
            microphone = pipeline.process_inbound_stream(session.id, frame).frame
            playback = pipeline.process_outbound(session, frame)
            pipeline.on_session_ended(session)
        finally:
            pipeline.close()
        wavs = {}
        for path in Path(directory).glob("*.wav"):
            with wave.open(str(path), "rb") as wav:
                wavs[path.stem.removeprefix("call_")] = {
                    "bits_per_sample": wav.getsampwidth() * 8,
                    "audio_bytes": base64.b64encode(wav.readframes(wav.getnframes())).decode(),
                }
        return {
            "microphone": base64.b64encode(microphone.data).decode(),
            "playback": base64.b64encode(playback.data).decode(),
            "wavs": wavs,
        }
