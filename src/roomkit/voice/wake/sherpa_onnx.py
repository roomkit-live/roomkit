"""Wake phrases chosen at run time, without training a model for each one."""

from __future__ import annotations

import os
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from roomkit.local_models import SHERPA_ONNX_STT, local_model_config
from roomkit.voice.utils import _get_np
from roomkit.voice.wake._matching import Match, Phrase, find, join_words, parse_phrase
from roomkit.voice.wake.base import WakeWordDetection, WakeWordDetector

if TYPE_CHECKING:
    from roomkit.voice.audio_frame import AudioFrame

KROKO_FR = "zipformer-fr-kroko-2025-08-06"
_FILES = ("encoder", "decoder", "joiner", "tokens")
# Kroko decodes 1.28 s at a time. A second decoder half a block later halves the
# wait for the block that completes a phrase.
_OFFSETS_SECONDS = (0.0, 0.64)


@dataclass(frozen=True)
class SherpaOnnxWakeWordConfig:
    """Sensitivity of the wake phrase detector.

    Attributes:
        max_distance: Largest accepted difference in sound, as a fraction of the
            phrase. Raise it to accept looser pronunciations, at the cost of
            more false wakes.
        boost: How strongly recognition favors the phrases. Zero turns this off.
    """

    max_distance: float = 0.125
    boost: float = 1.5

    def __post_init__(self) -> None:
        if not 0 <= self.max_distance < 1:
            raise ValueError("the wake word distance must be at least 0 and below 1")
        if not 0 <= self.boost <= 10:
            raise ValueError("the wake word boost must be between 0 and 10")


class SherpaOnnxWakeWordDetector(WakeWordDetector):
    """Local detector of French wake phrases on the Kroko streaming recognizer.

    It transcribes on CPU and compares the sound of the words with each phrase.
    Frames are mono or stereo PCM16 at any rate. Build it with :meth:`kroko_fr`;
    it needs ``pip install roomkit[sherpa-onnx]``.
    """

    def __init__(
        self, recognizer: Any, phrases: Sequence[Phrase], config: SherpaOnnxWakeWordConfig
    ) -> None:
        self._model: _Model | None = _Model(recognizer, tuple(phrases), config)
        self._lock = threading.Lock()
        self._streams: dict[str, _Stream] = {}

    @classmethod
    def kroko_fr(
        cls,
        phrases: Sequence[str],
        config: SherpaOnnxWakeWordConfig | None = None,
        *,
        directory: str | Path | None = None,
    ) -> Self:
        """Listen for these phrases with the French Kroko model.

        Args:
            phrases: Each in two words or more, preferably.
            config: The sensitivity.
            directory: Where the model's files are. By default, the model
                ``python -m roomkit.local_models download
                zipformer-fr-kroko-2025-08-06`` installed. Its weights are for
                noncommercial use.

        Raises:
            ValueError: No phrase, or one that is too short or holds anything
                but words.
            ModelNotDownloadedError: The model is not downloaded.
        """
        if isinstance(phrases, str):
            raise TypeError("phrases is a list of phrases")
        parsed = [parse_phrase(phrase) for phrase in phrases]
        if not parsed:
            raise ValueError("name at least one wake phrase")
        config = config or SherpaOnnxWakeWordConfig()
        return cls(_open(_model_files(directory), config.boost), parsed, config)

    @staticmethod
    def validate_phrase(phrase: str) -> str:
        """The phrase as it is listened for. It loads no model.

        Raises:
            ValueError: The phrase is too short or holds anything but words.
        """
        return parse_phrase(phrase).text

    @property
    def name(self) -> str:
        return "SherpaOnnxWakeWord"

    def process(self, frame: AudioFrame, stream: str) -> WakeWordDetection | None:
        sample = 2 * frame.channels
        if frame.sample_width != 2 or frame.channels not in (1, 2) or len(frame.data) % sample:
            raise ValueError("the wake word detector requires mono or stereo PCM16")
        detection = self._stream(stream, frame.sample_rate).process(frame)
        if detection is not None:
            # The same words must not be reported again with the next frame.
            self.reset(stream)
        return detection

    def _stream(self, stream: str, rate: int) -> _Stream:
        with self._lock:
            if self._model is None:
                raise RuntimeError("the wake word detector is closed")
            if stream not in self._streams:
                self._streams[stream] = _Stream(self._model, rate)
            return self._streams[stream]

    def reset(self, stream: str) -> None:
        with self._lock:
            self._streams.pop(stream, None)

    def close(self) -> None:
        with self._lock:
            self._model = None
            self._streams.clear()


class _Model:
    """The loaded model and what it listens for, shared by every stream."""

    def __init__(
        self, recognizer: Any, phrases: tuple[Phrase, ...], config: SherpaOnnxWakeWordConfig
    ) -> None:
        self.recognizer = recognizer
        self.phrases = phrases
        self.max_distance = config.max_distance
        spelled = [s for phrase in phrases for s in spellings(phrase.text)]
        self.hotwords = "/".join(spelled) if config.boost > 0 else None


class _Stream:
    """Recognizer state of one microphone."""

    def __init__(self, model: _Model, rate: int) -> None:
        self._rate = rate
        self._samples = 0
        self._lanes = [_Lane(model, rate, offset) for offset in _OFFSETS_SECONDS]

    def process(self, frame: AudioFrame) -> WakeWordDetection | None:
        if frame.sample_rate != self._rate:
            raise ValueError("the microphone rate changed during a wake word stream")
        np = _get_np()
        samples = np.frombuffer(frame.data, dtype="<i2").astype(np.float32) / 32768
        if frame.channels == 2:
            samples = samples.reshape(-1, 2).mean(axis=1)
        self._samples += len(samples)
        for lane in self._lanes:
            if found := lane.hear(samples):
                elapsed = self._samples / self._rate - found.start
                return WakeWordDetection(
                    phrase=found.phrase.text,
                    elapsed_ms=max(0.0, elapsed) * 1000,
                    confidence=1 - found.distance,
                )
        return None


class _Lane:
    def __init__(self, model: _Model, rate: int, offset: float) -> None:
        self._model = model
        self._rate = rate
        self._offset = offset
        self._last_text = ""
        self._stream = model.recognizer.create_stream(model.hotwords)
        if offset:
            # At the source's rate: sherpa-onnx resamples a stream from one rate only.
            self._accept(_get_np().zeros(round(offset * rate), dtype="float32"))

    def _accept(self, samples: Any) -> None:
        self._stream.accept_waveform(self._rate, samples)

    def hear(self, samples: Any) -> Match | None:
        recognizer = self._model.recognizer
        self._accept(samples)
        while recognizer.is_ready(self._stream):
            recognizer.decode_stream(self._stream)
            found = self._read()
            # Days of listening must not accumulate in one transcript.
            if recognizer.is_endpoint(self._stream):
                recognizer.reset(self._stream)
                self._last_text = ""
            if found is not None:
                return found
        return None

    def _read(self) -> Match | None:
        result = self._model.recognizer.get_result_all(self._stream)
        if result.text == self._last_text:
            return None
        self._last_text = result.text
        origin = result.start_time - self._offset
        words = join_words(result.tokens, result.timestamps, origin)
        return find(words, self._model.phrases, self._model.max_distance)


def spellings(phrase: str) -> list[str]:
    """The ways Kroko may write a phrase. It hears the greeting "hey" as "Et"."""
    first, *others = (word[:1].upper() + word[1:] for word in phrase.split(" "))
    if not others:
        return [first]
    rest = " ".join(others)
    openings = ["Et", "Hey"] if first in ("Hey", "Hé") else [first]
    return [f"{opening}{mark} {rest}" for opening in openings for mark in ("", ",")]


def _model_files(directory: str | Path | None) -> dict[str, str]:
    if directory is None:
        config = local_model_config(KROKO_FR, kind=SHERPA_ONNX_STT)
        return {name: config[name] for name in _FILES}
    files = {
        name: str(Path(directory) / ("tokens.txt" if name == "tokens" else f"{name}.onnx"))
        for name in _FILES
    }
    for file in files.values():
        if not os.path.isfile(file):
            raise FileNotFoundError(f"missing wake word model file: {file}")
    return files


def _open(files: dict[str, str], boost: float) -> Any:
    try:
        import sherpa_onnx
    except ImportError as exc:
        raise ImportError(
            "sherpa-onnx is required for SherpaOnnxWakeWordDetector. "
            "Install it with: pip install roomkit[sherpa-onnx]"
        ) from exc

    with tempfile.TemporaryDirectory(prefix="roomkit-kroko-") as directory:
        boosting: dict[str, Any] = {"decoding_method": "greedy_search"}
        if boost > 0:
            vocabulary = Path(directory) / "bpe.vocab"
            vocabulary.write_text(_pieces(files["tokens"]), encoding="utf-8")
            boosting = {
                "decoding_method": "modified_beam_search",
                "hotwords_score": boost,
                "modeling_unit": "bpe",
                "bpe_vocab": str(vocabulary),
            }
        return sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=files["tokens"],
            encoder=files["encoder"],
            decoder=files["decoder"],
            joiner=files["joiner"],
            # One core is enough for a model that runs all day.
            num_threads=1,
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=5.0,
            rule2_min_trailing_silence=1.6,
            rule3_min_utterance_length=30.0,
            **boosting,
        )


def _pieces(tokens: str) -> str:
    """The export has no piece vocabulary. Token order stands in for the scores."""
    lines = []
    for line in Path(tokens).read_text(encoding="utf-8").splitlines():
        piece, _, index = line.rpartition(" ")
        if piece and not piece.startswith("<"):
            lines.append(f"{piece}\t-{index}\n")
    return "".join(lines)
