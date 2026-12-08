"""An implicitly admitted stream can end while a frame stage is preparing it."""

from __future__ import annotations

import threading

from roomkit.voice import AudioFrame, VoiceSession
from roomkit.voice.pipeline import AudioPipeline, AudioPipelineConfig
from roomkit.voice.pipeline.aec.mock import MockAECProvider


def test_a_reference_is_discarded_when_its_first_reset_ends_the_session() -> None:
    caller = VoiceSession(id="a", room_id="r", channel_id="c", participant_id="p")

    class Echo(MockAECProvider):
        def reset(self, stream: str) -> None:
            super().reset(stream)
            if len(self.reset_streams) == 1:
                pipeline.on_session_ended(caller)

    echo = Echo()
    pipeline = AudioPipeline(AudioPipelineConfig(aec=echo))
    frame = AudioFrame(data=bytes(2), sample_rate=16000)
    pipeline.feed_aec_reference(frame, caller.id)
    pipeline.feed_aec_reference(frame, caller.id)
    assert echo.reference_streams == []
    assert echo.reset_streams == ["a", "a"]


def test_an_activity_callback_can_release_its_own_stream() -> None:
    class Echo(MockAECProvider):
        def set_stream_active(self, stream: str, active: bool) -> None:
            super().set_stream_active(stream, active)
            if active:
                pipeline.release_stream(stream)

    echo = Echo()
    pipeline = AudioPipeline(AudioPipelineConfig(aec=echo))
    pipeline.set_aec_active("a", True)
    assert echo.active_changes == [("a", True), ("a", False)]


def test_a_pending_reset_allows_another_stream_to_process_audio() -> None:
    entering, resume = threading.Event(), threading.Event()

    class Echo(MockAECProvider):
        def reset(self, stream: str) -> None:
            if stream == "a":
                entering.set()
                assert resume.wait(timeout=3)
            super().reset(stream)

    echo = Echo()
    pipeline = AudioPipeline(AudioPipelineConfig(aec=echo))
    frame = AudioFrame(data=bytes(2), sample_rate=16000)
    worker = threading.Thread(target=pipeline.process_inbound_stream, args=("a", frame))
    worker.start()
    try:
        assert entering.wait(timeout=3)
        pipeline.process_inbound_stream("b", frame)
        assert echo.streams == ["b"]
    finally:
        resume.set()
        worker.join(timeout=3)
    assert echo.streams == ["b", "a"]


def test_two_activity_callbacks_can_release_each_others_streams() -> None:
    ready = threading.Barrier(2)

    class Echo(MockAECProvider):
        def set_stream_active(self, stream: str, active: bool) -> None:
            super().set_stream_active(stream, active)
            if active:
                ready.wait(timeout=3)
                pipeline.release_stream("a" if stream == "b" else "b")

    echo = Echo()
    pipeline = AudioPipeline(AudioPipelineConfig(aec=echo))
    workers = [
        threading.Thread(target=pipeline.set_aec_active, args=(key, True), daemon=True)
        for key in ("a", "b")
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=3)
        assert not worker.is_alive()
    for key in ("a", "b"):
        assert [active for stream, active in echo.active_changes if stream == key] == [True, False]


def test_reset_cannot_feed_audio_to_stages_that_have_yet_to_be_reset() -> None:
    caller = VoiceSession(id="a", room_id="r", channel_id="c", participant_id="p")
    frame = AudioFrame(data=bytes(2), sample_rate=16000)

    class Echo(MockAECProvider):
        def reset(self, stream: str) -> None:
            super().reset(stream)
            pipeline.process_inbound_stream(stream, frame)
            pipeline.process_outbound(caller, frame)

    echo = Echo()
    pipeline = AudioPipeline(AudioPipelineConfig(aec=echo))
    pipeline.process_inbound_stream("a", frame)
    pipeline.on_session_ended(caller)
    assert echo.reset_streams == ["a", "a"]
    assert echo.streams == ["a"]
    assert echo.reference_streams == []
