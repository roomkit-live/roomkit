"""Run a recording through the standalone pipeline and observe its public callbacks."""

from __future__ import annotations

import asyncio
import inspect
from typing import TYPE_CHECKING, Any

from roomkit.voice import AudioFrame, VoiceSession
from roomkit.voice.pipeline import (
    AudioPipeline,
    AudioPipelineConfig,
    MockAudioRecorder,
    RecordingConfig,
)
from roomkit.voice.pipeline.recorder import RecordingHandle, RecordingResult

if TYPE_CHECKING:
    from collections.abc import Mapping

    from roomkit import RoomKit
    from tests.conformance._harness import Harness


async def recording_lifecycle(
    _kit: RoomKit, _harness: Harness, spec: Mapping[str, Any]
) -> dict[str, Any]:
    session = VoiceSession(id="caller", room_id="room", participant_id="alice", channel_id="voice")
    recorder = MockAudioRecorder()
    pipeline = AudioPipeline(
        AudioPipelineConfig(recorder=recorder, recording_config=RecordingConfig())
    )
    frame = AudioFrame(data=b"\x05\x00", sample_rate=16000)
    notices: list[str] = []
    sessions: list[VoiceSession] = []
    recordings: list[tuple[str, list[str]]] = []
    entered, release, reported = asyncio.Event(), asyncio.Event(), asyncio.Event()
    finalized_before_release = False

    def started(s: VoiceSession, handle: RecordingHandle) -> None:
        sessions.append(s)
        recordings.append((handle.id, [handle.path]))
        notices.append("started")

    async def wait_to_start(s: VoiceSession, handle: RecordingHandle) -> None:
        entered.set()
        await release.wait()
        started(s, handle)

    def stopped(s: VoiceSession, result: RecordingResult) -> None:
        sessions.append(s)
        recordings.append((result.id, result.urls))
        notices.append("stopped")
        reported.set()

    held = spec.get("hold_start", False)
    pipeline.on_recording_started(wait_to_start if held else started)
    pipeline.on_recording_stopped(stopped)

    async def activate() -> None:
        pipeline.on_session_active(session)
        if held:
            await asyncio.wait_for(entered.wait(), 2)

    def audio() -> None:
        pipeline.process_inbound(session, frame)
        pipeline.process_outbound(session, frame)

    def accept() -> None:
        nonlocal finalized_before_release
        finalized_before_release = len(recorder.stopped) == 1
        release.set()

    actions = {
        "activate": activate,
        "audio": audio,
        "end": lambda: pipeline.on_session_ended(session),
        "reset": pipeline.reset,
        "close": pipeline.close,
        "accept": accept,
    }
    try:
        for action in spec["actions"]:
            result = actions[action]()
            if inspect.isawaitable(result):
                await result
        await asyncio.wait_for(reported.wait(), 2)
        return {
            "notices": notices,
            "original_session": all(s is session for s in sessions),
            "matching_handle": len(recordings) == 2 and recordings[0] == recordings[1],
            "inbound_frames": len(recorder.inbound_frames),
            "outbound_frames": len(recorder.outbound_frames),
            "finalized_before_release": finalized_before_release,
        }
    finally:
        release.set()
        pipeline.close()
