"""Pipeline debug taps — diagnostic audio capture at stage boundaries (RFC §12.3.15).

Captures audio at every processing stage into separate WAV files, allowing
developers to compare the signal before and after each transformation::

    config = AudioPipelineConfig(
        denoiser=denoiser,
        vad=vad,
        debug_taps=PipelineDebugTaps(output_dir="./debug_audio/"),
    )

Output files are numbered by pipeline order::

    debug_audio/
      {session_id}_00_transport_raw.wav   (a transport that cancels echo itself)
      {session_id}_01_raw.wav
      {session_id}_02_post_aec.wav
      {session_id}_03_post_agc.wav
      {session_id}_04_post_denoiser.wav
      {session_id}_05_post_vad_speech_001.wav
      {session_id}_06_outbound_raw.wav
      {session_id}_07_outbound_final.wav
      {session_id}_08_aec_reference.wav   (a transport that cancels echo itself)

With an AEC in the transport, ``raw`` is already echo-cancelled: the transport's
``transport_raw`` and ``aec_reference`` are aligned with it sample for sample.
"""

from __future__ import annotations

import logging
import re
import wave
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from roomkit.voice.audio_frame import AudioFrame

logger = logging.getLogger("roomkit.voice.pipeline.debug_taps")

# WAV stores 8-bit PCM as offset binary; AudioFrame stores signed PCM.
_WAV_PCM8 = bytes(sample ^ 0x80 for sample in range(256))

# Stage name → (numeric prefix, label)
_STAGE_ORDER: dict[str, tuple[str, str]] = {
    "transport_raw": ("00", "transport_raw"),
    "raw": ("01", "raw"),
    "post_aec": ("02", "post_aec"),
    "post_agc": ("03", "post_agc"),
    "post_denoiser": ("04", "post_denoiser"),
    "post_vad_speech": ("05", "post_vad_speech"),
    "outbound_raw": ("06", "outbound_raw"),
    "outbound_final": ("07", "outbound_final"),
    "aec_reference": ("08", "aec_reference"),
}

ALL_STAGES = list(_STAGE_ORDER.keys())

# Pattern for sanitizing session IDs used in filenames
_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9_\-.]")


@dataclass
class PipelineDebugTaps:
    """Configuration for pipeline debug audio capture.

    Attributes:
        output_dir: Directory for debug WAV files. A path with a ``..``
            component raises ``ValueError``.
        stages: Which stages to capture — a list of stage names, or
            ``["all"]`` to capture every stage boundary. Valid names:
            ``raw``, ``post_aec``, ``post_agc``, ``post_denoiser``,
            ``post_vad_speech``, ``outbound_raw``, ``outbound_final``, and from
            a transport that cancels echo itself ``transport_raw`` and
            ``aec_reference``.
        session_scoped: Prefix files with session ID.
    """

    output_dir: str = ""
    """Directory for debug WAV files."""

    stages: list[str] = field(default_factory=lambda: ["all"])
    """Which stages to capture (default: all)."""

    session_scoped: bool = True
    """Prefix files with session ID."""

    def __post_init__(self) -> None:
        _check_output_dir(self.output_dir)


def _check_output_dir(output_dir: str) -> str:
    """*output_dir*, refused with ``ValueError`` when it has a ``..``
    component. The taps write the call's audio in the clear: a traversal is a
    configuration error, never swapped for another place, as the recorders
    refuse such a storage."""
    if ".." in PurePath(output_dir).parts:
        raise ValueError(f"Debug taps output_dir must not contain '..': {output_dir}")
    return output_dir


class _DebugWavWriter:
    """Manages a single WAV writer that opens lazily on first write."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._writer: wave.Wave_write | None = None
        self._resources = ExitStack()
        self._lock = Lock()
        self._occupied = False
        self._bytes_written = 0

    def write(self, frame: AudioFrame) -> None:
        """Write audio frame data to the WAV file."""
        self.write_raw(
            frame.data,
            sample_rate=frame.sample_rate,
            channels=frame.channels,
            sample_width=frame.sample_width,
        )

    def write_raw(
        self,
        data: bytes,
        *,
        sample_rate: int = 16000,
        channels: int = 1,
        sample_width: int = 2,
    ) -> None:
        """Write raw PCM bytes using the first frame's format."""
        if not data:
            return
        with self._lock:
            if self._occupied:
                return
            if self._writer is None:
                self._writer = self._open(sample_rate, channels, sample_width)
            if self._writer is not None:
                self._writer.writeframes(data.translate(_WAV_PCM8) if sample_width == 1 else data)
                self._bytes_written += len(data)
                return
            self._occupied = True
        # A logging handler may close the tap.
        logger.warning("Diagnostic WAV already exists, preserving %s", self._path)

    def _open(self, sample_rate: int, channels: int, sample_width: int) -> wave.Wave_write | None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with ExitStack() as resources:
            try:
                output = resources.enter_context(self._path.open("xb"))
            except FileExistsError:
                return None
            # wave leaves caller-owned streams open. Close the WAV header before its file.
            writer = resources.enter_context(wave.open(output, "wb"))
            writer.setnchannels(channels)
            writer.setsampwidth(sample_width)
            writer.setframerate(sample_rate)
            self._resources = resources.pop_all()
            return writer

    @property
    def bytes_written(self) -> int:
        return self._bytes_written

    def close(self) -> None:
        with self._lock:
            self._resources.close()
            self._writer = None


class DebugTapSession:
    """Manages debug tap writers for a single voice session."""

    def __init__(self, config: PipelineDebugTaps, session_id: str) -> None:
        self._config = config
        # Sanitize session_id to prevent path traversal in filenames
        self._session_id = _SAFE_FILENAME_RE.sub("_", session_id)
        # Checked again: the config is mutable after it was built.
        self._output_dir = Path(_check_output_dir(config.output_dir)).resolve()
        self._enabled_stages = self._resolve_stages(config.stages)
        self._writers: dict[str, _DebugWavWriter] = {}
        self._vad_segment_count: int = 0

        logger.warning(
            "Pipeline debug taps enabled for session %s — stages: %s, output: %s",
            self._session_id,
            self._enabled_stages,
            self._output_dir,
        )

    @staticmethod
    def _resolve_stages(stages: list[str]) -> set[str]:
        if not stages or "all" in stages:
            return set(ALL_STAGES)
        valid = set()
        for s in stages:
            if s in _STAGE_ORDER:
                valid.add(s)
            else:
                logger.warning("Unknown debug tap stage: %r (ignored)", s)
        return valid

    def _get_writer(self, stage: str) -> _DebugWavWriter:
        """Get or create a writer for the given stage."""
        if stage not in self._writers:
            prefix, label = _STAGE_ORDER[stage]
            if self._config.session_scoped:
                filename = f"{self._session_id}_{prefix}_{label}.wav"
            else:
                filename = f"{prefix}_{label}.wav"
            return self._writers.setdefault(stage, _DebugWavWriter(self._output_dir / filename))
        return self._writers[stage]

    def tap(self, stage: str, frame: AudioFrame) -> None:
        """Record a frame at the given pipeline stage (if enabled)."""
        if stage not in self._enabled_stages:
            return
        try:
            self._get_writer(stage).write(frame)
        except Exception:
            logger.exception("Debug tap write error at stage %s", stage)

    def tap_vad_speech(
        self,
        audio_bytes: bytes,
        *,
        sample_rate: int = 16000,
        channels: int = 1,
        sample_width: int = 2,
    ) -> None:
        """Record accumulated VAD speech segment."""
        if "post_vad_speech" not in self._enabled_stages:
            return
        self._vad_segment_count += 1
        prefix, label = _STAGE_ORDER["post_vad_speech"]
        seg = f"{self._vad_segment_count:03d}"
        if self._config.session_scoped:
            filename = f"{self._session_id}_{prefix}_{label}_{seg}.wav"
        else:
            filename = f"{prefix}_{label}_{seg}.wav"
        writer = _DebugWavWriter(self._output_dir / filename)
        try:
            writer.write_raw(
                audio_bytes,
                sample_rate=sample_rate,
                channels=channels,
                sample_width=sample_width,
            )
        except Exception:
            logger.exception(
                "Debug tap write error for VAD speech segment %d",
                self._vad_segment_count,
            )
        finally:
            writer.close()

    @property
    def total_bytes_written(self) -> int:
        return sum(w.bytes_written for w in self._writers.values())

    def close(self) -> None:
        """Close all WAV writers."""
        for writer in self._writers.values():
            try:
                writer.close()
            except Exception:
                logger.exception("Error closing debug tap writer")
        self._writers.clear()
        logger.debug(
            "Debug taps closed for session %s — total bytes: %d",
            self._session_id,
            self.total_bytes_written,
        )
