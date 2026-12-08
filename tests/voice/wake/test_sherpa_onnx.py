"""SherpaOnnxWakeWordDetector, on a scripted recognizer."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from roomkit.local_models import ModelNotDownloadedError
from roomkit.voice import AudioFrame
from roomkit.voice.wake import SherpaOnnxWakeWordConfig, SherpaOnnxWakeWordDetector
from roomkit.voice.wake.sherpa_onnx import spellings

pytest.importorskip("numpy")
RATE = 16000


class FakeStream:
    def __init__(self) -> None:
        self.rates: set[int] = set()
        self.samples: list[float] = []
        self.decoded = self.begun = 0

    def accept_waveform(self, rate, samples) -> None:
        self.rates.add(rate)
        self.samples.extend(samples)


class FakeRecognizer:
    """Decodes a second at a time. A block whose first sample is loud holds the phrase."""

    def __init__(self, text: str = "Salut Marcel") -> None:
        self.text = text
        self.streams: list[FakeStream] = []
        self.hotwords: list[str | None] = []
        self.options: dict = {}
        self.ends = False

    def from_transducer(self, **options):
        self.options = options
        if vocabulary := options.get("bpe_vocab"):
            with open(vocabulary, encoding="utf-8") as file:
                self.options["pieces"] = file.read()
        return self

    def create_stream(self, hotwords=None):
        self.hotwords.append(hotwords)
        self.streams.append(FakeStream())
        return self.streams[-1]

    def is_ready(self, stream) -> bool:
        return len(stream.samples) - stream.decoded >= max(stream.rates)

    def decode_stream(self, stream) -> None:
        stream.decoded += max(stream.rates)

    def get_result_all(self, stream):
        rate = max(stream.rates)
        loud = [i for i in range(stream.begun, stream.decoded) if stream.samples[i] > 0.4]
        if not loud:
            return SimpleNamespace(text="", tokens=[], timestamps=[], start_time=0.0)
        start = stream.begun / rate
        words = [f" {word}" for word in self.text.split()]
        times = [loud[0] / rate - start + 0.1 * i for i in range(len(words))]
        return SimpleNamespace(text=self.text, tokens=words, timestamps=times, start_time=start)

    def is_endpoint(self, stream) -> bool:
        return self.ends

    def reset(self, stream) -> None:
        stream.begun = stream.decoded


@pytest.fixture
def recognizer(monkeypatch):
    fake = FakeRecognizer()
    monkeypatch.setitem(sys.modules, "sherpa_onnx", SimpleNamespace(OnlineRecognizer=fake))
    return fake


@pytest.fixture
def directory(tmp_path):
    for name in ("encoder.onnx", "decoder.onnx", "joiner.onnx"):
        (tmp_path / name).touch()
    (tmp_path / "tokens.txt").write_text("<blk> 0\n▁ma 1\nr 2\n", encoding="utf-8")
    return tmp_path


def block(level: int = 0, *, rate: int = RATE, channels: int = 1) -> AudioFrame:
    """Twenty milliseconds whose first sample has this level."""
    data = (level.to_bytes(2, "little", signed=True) * channels).ljust(
        rate // 50 * 2 * channels, b"\0"
    )
    return AudioFrame(data=data, sample_rate=rate, channels=channels, sample_width=2)


def hear(detector, frames, stream="mic"):
    for i, frame in enumerate(frames):
        if detection := detector.process(frame, stream):
            return i, detection
    return None


@pytest.mark.parametrize(("rate", "channels"), [(16000, 1), (48000, 1), (24000, 2)])
def test_a_phrase_is_placed_where_it_began_at_any_rate(recognizer, directory, rate, channels):
    detector = SherpaOnnxWakeWordDetector.kroko_fr(["salut marcel"], directory=directory)
    quiet, loud = block(rate=rate, channels=channels), block(20000, rate=rate, channels=channels)
    heard = hear(detector, [*[quiet] * 30, loud, *[quiet] * 60])
    assert heard is not None
    index, detection = heard
    # Said at 0.6 s. The second decoder, 0.64 s ahead, completes its block first.
    assert detection.phrase == "salut marcel"
    assert detection.confidence == pytest.approx(1)
    assert (index + 1) * 20 - detection.elapsed_ms == pytest.approx(600, abs=1)
    assert all(stream.rates == {rate} for stream in recognizer.streams)


def test_a_phrase_is_reported_once_and_streams_are_independent(recognizer, directory):
    detector = SherpaOnnxWakeWordDetector.kroko_fr(["salut marcel"], directory=directory)
    said = [block(20000), *[block()] * 60]
    assert hear(detector, said, "one") is not None
    assert hear(detector, [block()] * 100, "one") is None
    assert hear(detector, [block()] * 100, "two") is None
    assert len(recognizer.streams) == 6  # two decoders a stream, "one" begun twice


def test_a_transcript_is_forgotten_at_the_end_of_an_utterance(recognizer, directory):
    recognizer.text, recognizer.ends = "Bonjour madame", True
    detector = SherpaOnnxWakeWordDetector.kroko_fr(["salut marcel"], directory=directory)
    assert hear(detector, [block(20000), *[block()] * 100]) is None
    assert all(stream.begun == stream.decoded > 0 for stream in recognizer.streams)


def test_recognition_favors_the_phrases_as_kroko_writes_them(recognizer, directory):
    detector = SherpaOnnxWakeWordDetector.kroko_fr(["hey nova"], directory=directory)
    detector.process(block(), "mic")
    assert recognizer.hotwords == ["Et Nova/Et, Nova/Hey Nova/Hey, Nova"] * 2
    assert recognizer.options["decoding_method"] == "modified_beam_search"
    assert recognizer.options["pieces"] == "▁ma\t-1\nr\t-2\n"
    assert spellings("ordinateur") == ["Ordinateur"]

    plain = SherpaOnnxWakeWordConfig(boost=0)
    detector = SherpaOnnxWakeWordDetector.kroko_fr(["hey nova"], plain, directory=directory)
    detector.process(block(), "mic")
    assert recognizer.hotwords[2:] == [None, None]
    assert recognizer.options["decoding_method"] == "greedy_search"


def test_phrases_are_checked_before_the_model_is_opened(tmp_path, monkeypatch):
    def refused(*phrases: str) -> str:
        with pytest.raises(ValueError) as caught:
            SherpaOnnxWakeWordDetector.kroko_fr(phrases, directory="missing")
        return str(caught.value)

    assert "at least one" in refused()
    assert "too short" in refused("salut")
    assert "words only" in refused("ok marcel/2")
    with pytest.raises(TypeError):
        SherpaOnnxWakeWordDetector.kroko_fr("salut marcel")
    with pytest.raises(FileNotFoundError, match="encoder.onnx"):
        SherpaOnnxWakeWordDetector.kroko_fr(["salut marcel"], directory="missing")
    monkeypatch.setenv("ROOMKIT_MODELS_DIR", str(tmp_path))
    with pytest.raises(ModelNotDownloadedError, match="download zipformer-fr-kroko"):
        SherpaOnnxWakeWordDetector.kroko_fr(["salut marcel"])


def test_a_phrase_can_be_checked_as_it_is_typed():
    assert SherpaOnnxWakeWordDetector.validate_phrase("  hey   nova ") == "hey nova"
    with pytest.raises(ValueError, match="too short"):
        SherpaOnnxWakeWordDetector.validate_phrase("")


@pytest.mark.parametrize(
    "values", [{"max_distance": 1.0}, {"max_distance": float("nan")}, {"boost": -1.0}]
)
def test_invalid_sensitivity_is_refused(values):
    with pytest.raises(ValueError):
        SherpaOnnxWakeWordConfig(**values)


def test_audio_it_cannot_read_and_a_closed_detector_are_refused(recognizer, directory):
    detector = SherpaOnnxWakeWordDetector.kroko_fr(["salut marcel"], directory=directory)
    with pytest.raises(ValueError, match="PCM16"):
        detector.process(AudioFrame(data=b"\0" * 4, sample_rate=RATE, sample_width=4), "mic")
    detector.process(block(), "mic")
    with pytest.raises(ValueError, match="rate changed"):
        detector.process(block(rate=48000), "mic")
    detector.close()
    with pytest.raises(RuntimeError, match="closed"):
        detector.process(block(), "mic")
