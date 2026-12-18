"""Hardware-free tests of paired playback and recognition sample alignment."""

from __future__ import annotations

from dataclasses import replace

import pytest

from roomkit.voice import AudioFrame
from roomkit.voice.pipeline import (
    DenoisedVADProvider,
    MockDenoiserProvider,
    MockVADProvider,
    PlaybackDenoiserProvider,
    VADEvent,
    VADEventType,
)

np = pytest.importorskip("numpy")


def _constant(value: int) -> AudioFrame:
    return AudioFrame(value.to_bytes(2, "little", signed=True) * 320)


def test_reference_is_local_and_failure_does_not_drop_capture(
    caplog: pytest.LogCaptureFixture,
) -> None:
    seen = []

    def read(frame: AudioFrame, stream: str) -> AudioFrame | None:
        seen.append((frame.timestamp_ms, stream))
        if len(seen) > 1:
            raise OSError("private test detail")
        return AudioFrame(bytes(1280), channels=2)

    den = PlaybackDenoiserProvider(read)
    for i in range(7):
        src = replace(_constant(i + 10), timestamp_ms=20 * i, metadata={"test": i})
        out = den.process(src, "mic")
        assert out.timestamp_ms == src.timestamp_ms and out.metadata == {"test": i}
        assert out.data == _constant(0 if i < 3 else i + 7).data
    assert seen == [(20 * i, "mic") for i in range(7)]
    assert "private test detail" not in caplog.text
    assert caplog.text.count("Playback reference unavailable") == 1
    den.reset("mic")
    assert den.process(_constant(123), "mic").data == bytes(640)
    den.close()
    assert den.process(_constant(23), "mic") == _constant(23)


@pytest.mark.parametrize("gain", [-0.1, 24.1, float("nan"), float("inf")])
def test_invalid_gain(gain: float) -> None:
    with pytest.raises(ValueError, match="gain_db"):
        PlaybackDenoiserProvider(lambda f, s: None, gain_db=gain)


def test_mismatched_format_warns_once_and_resets_delay(caplog: pytest.LogCaptureFixture) -> None:
    den = PlaybackDenoiserProvider(lambda f, s: None)
    den.process(_constant(32), "mic")
    wrong = AudioFrame(bytes(960), sample_rate=24000)
    for _ in range(2):
        assert den.process(wrong, "mic") is wrong
    assert caplog.text.count("Unsupported playback") == 1
    for _ in range(3):
        assert den.process(_constant(7), "mic").data == bytes(640)


@pytest.mark.parametrize("channel", [0, 1])
def test_projection_reduces_either_channel_and_preserves_an_unrelated_stream(channel: int) -> None:
    rng = np.random.default_rng(175)
    ref = rng.integers(-7000, 7001, (70, 320, 2), dtype="<i2")
    other = rng.integers(-900, 900, (70, 320), dtype="<i2")
    reference = None
    den = PlaybackDenoiserProvider(lambda f, s: reference)
    echo = []
    for i, x in enumerate(ref):
        reference = AudioFrame(x.tobytes(), channels=2)
        src = ref[i - 3, :, channel].tobytes() if i >= 3 else bytes(640)
        out = den.process(AudioFrame(src), "speaker")
        echo.append(np.frombuffer(out.data, "<i2"))
        control = den.process(AudioFrame(other[i].tobytes()), "unrelated")
        assert control.data == (other[i - 3].tobytes() if i >= 3 else bytes(640))
    assert np.std(echo[-10:]) < np.std(ref[-10:, :, channel]) * 0.2
    reference = None
    for _ in range(3):
        out = den.process(_constant(1), "unrelated")
        assert len(out.data) == 640
    for i in range(3):
        out = den.process(_constant(0), "speaker")
        assert out.data == ref[64 + i, :, channel].tobytes()
    den.close()


def test_detection_copy_never_returns_unavailable_or_cross_stream_samples() -> None:
    end = VADEventType.SPEECH_END
    detector = MockVADProvider(
        [
            VADEvent(end, bytes(640)),
            VADEvent(end, bytes(1280)),
            VADEvent(end, bytes(6400)),
            VADEvent(end, None),
        ]
    )
    den = MockDenoiserProvider()
    vad = DenoisedVADProvider(detector, den, delay_ms=20)
    for stream, value in [("a", 11), ("b", 12)]:
        assert vad.process(_constant(value), stream).audio_bytes == bytes(640)
    vad.reset("a")
    assert vad.process(_constant(13), "a").audio_bytes == bytes(640)
    assert vad.process(_constant(14), "b").audio_bytes == bytes(640) + _constant(12).data
    # Samples no longer kept: the end is told, empty. The detector's own absence stays.
    assert vad.process(_constant(15), "b").audio_bytes == b""
    assert vad.process(_constant(16), "b").audio_bytes is None
    vad.close()


def test_bad_detection_copy_fails_before_detector() -> None:
    class Broken(MockDenoiserProvider):
        def process(self, frame: AudioFrame, stream: str) -> AudioFrame:
            return replace(frame, data=b"")

    detector = MockVADProvider()
    vad = DenoisedVADProvider(detector, Broken())
    with pytest.raises(ValueError, match="changed"):
        vad.process(_constant(10), "demo")
    assert not detector.frames


def test_double_talk_matches_rust_probe() -> None:
    """An independent voice joins the delayed left channel after 40 blocks."""
    import struct

    state = 1
    echo = [0] * 960
    current = None
    provider = PlaybackDenoiserProvider(lambda frame, stream: current)
    for i in range(55):
        samples = []
        for _ in range(640):
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            samples.append((state >> 18) - 8192)
        current = AudioFrame(struct.pack("<640h", *samples), channels=2)
        echo.extend(samples[::2])
        mic = [
            v + ((k * 1237) % 4001 - 2000 if i >= 40 else 0)
            for k, v in enumerate(echo[i * 320 : (i + 1) * 320])
        ]
        result = provider.process(AudioFrame(struct.pack("<320h", *mic)), "desk")
    probes = struct.unpack("<320h", result.data)[::32]
    assert probes == pytest.approx(
        [1124, 2907, 2798, 1841, 591, -681, -1524, -2715, -3228, -1998], abs=1
    )
    provider.close()
