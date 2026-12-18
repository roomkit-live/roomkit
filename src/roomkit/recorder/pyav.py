"""PyAV-based media recorder — muxes audio + video into a single MP4."""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from roomkit.recorder._pyav_mux import (
    ENCODED_VIDEO_CODECS,
    AudioTrackFormat,
    EncodedSizeProbe,
    audio_track_format,
    compute_pts,
    create_stream,
    h264_annex_b,
    import_av,
    raw_picture_size,
    require_single_file,
    safe_mux,
)
from roomkit.recorder.base import (
    MediaRecorder,
    MediaRecordingConfig,
    MediaRecordingHandle,
    MediaRecordingResult,
    RecordingTrack,
    validate_recording_format,
    validate_storage_path,
)
from roomkit.voice.pipeline.recorder.base import encrypt_finished_recording

logger = logging.getLogger("roomkit.recorder.pyav")

# What a compressed track keeps while no picture of it can be decoded: the
# parameter sets its next keyframe is read with, however often it repeats them.
_MAX_PACKETS_BEFORE_A_PICTURE = 64


@dataclass(frozen=True, slots=True)
class _Payload:
    """Media as its track described it when it came: a camera may change the
    size of its picture while the track is recorded."""

    data: bytes
    timestamp_ms: float | None
    codec: str
    width: int | None
    height: int | None


@dataclass
class _TrackState:
    """Per-track muxing state."""

    track: RecordingTrack
    audio: AudioTrackFormat | None = None  # how to read this track's PCM, audio only
    stream: Any = None
    frame_count: int = 0
    last_pts: int = -1  # monotonic guard for PTS (video)
    audio_end: int = 0  # next expected sample position (audio cursor)
    video_fps: int = 30  # stream rate for video timestamp→PTS conversion
    decoder: Any = None  # codec context for decoding encoded video
    probe: EncodedSizeProbe | None = None  # reads encoded video until its size is known
    pending: list[_Payload] = field(default_factory=list)
    first_ms: float | None = None  # when its media began, kept or not
    t0_ms: float = 0.0  # per-track timestamp origin
    ended: bool = False
    wrote_packet: bool = False
    mux_error_logged: bool = False  # per-track first-error suppression flag


@dataclass
class _RecordingState:
    """Per-recording muxing state."""

    config: MediaRecordingConfig = field(default_factory=MediaRecordingConfig)
    tracks: dict[str, _TrackState] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    container: Any = None
    path: str = ""
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    encoding_started: bool = False
    closed: bool = False
    owns_file: bool = False


class PyAVMediaRecorder(MediaRecorder):
    """Muxes audio (AAC) and video (H.264/VP9) into a single MP4 via PyAV.

    Storage is a local directory (default ``./recordings``). Each recording
    owns one file. ``format`` is the extension of a container FFmpeg writes
    as a single file (mp4, mkv, webm, ts, wav and so on): a playlist (m3u8,
    mpd) or an image sequence is refused, its other files being out of the
    cipher's reach. Choose codecs compatible with the container.
    Use a recording cipher or declare storage encrypted at rest. Both stop
    and close protect the file, even when the container trailer fails.

    MP4 requires all streams to exist before any data is muxed.
    Streams are created when all registered tracks are "ready":

    - Audio tracks are ready immediately (codec is known at registration).
    - Video tracks become ready when the first frame arrives (the tap
      populates ``track.codec`` from the frame).

    If only some tracks have data, frames are buffered until all tracks
    are ready.  Once ready, all streams are created and buffered frames
    are flushed. Screen shares use the same video path as cameras. At stop,
    tracks that sent no frames cannot keep other tracks from being written.
    Only tracks that wrote packets are reported, including those already ended.

    A/V sync strategy: both audio and video PTS are derived from each
    frame's capture timestamp (set at acquisition time), so playback
    speed matches real time regardless of the configured stream rate
    or actual capture FPS.  Falls back to frame-count PTS when
    timestamps are unavailable.

    A video stream keeps the size of its track's first picture: later ones of
    another size are scaled to it.

    Thread-safe: each recording has its own lock so video frames from
    capture threads and audio from the event loop can write concurrently.
    """

    @property
    def name(self) -> str:
        return "pyav"

    def __init__(self) -> None:
        self._av = import_av()
        self._recordings: dict[str, _RecordingState] = {}

    # -- lifecycle -----------------------------------------------------------

    def on_recording_start(self, config: MediaRecordingConfig) -> MediaRecordingHandle:
        if config.encryption is None and not config.storage_encrypted_at_rest:
            raise ValueError(
                "PyAVMediaRecorder requires MediaRecordingConfig.encryption or "
                "storage_encrypted_at_rest=True"
            )
        fmt = validate_recording_format(config.format)
        require_single_file(self._av, fmt)
        handle_id = uuid4().hex[:12]
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        storage = config.storage or os.path.join(os.getcwd(), "recordings")
        resolved = validate_storage_path(storage)
        path = os.path.join(resolved, f"room_{handle_id}_{ts}.{fmt}")

        state = _RecordingState(config=config, path=path)
        self._recordings[handle_id] = state

        handle = MediaRecordingHandle(
            id=handle_id,
            room_id="",
            state="recording",
            started_at=state.started_at,
            path=path,
        )
        logger.info("PyAV recording created: %s → %s", handle_id, path)
        return handle

    def on_recording_stop(self, handle: MediaRecordingHandle) -> MediaRecordingResult:
        state = self._recordings.pop(handle.id, None)
        if state is None:
            return MediaRecordingResult(id=handle.id)

        with state.lock:
            state.closed = True
            try:
                self._finish(state)
            finally:
                handle.state = "stopped"
                url, size_bytes = self._store_at_rest(state)
        return MediaRecordingResult(
            id=handle.id,
            url=url,
            duration_seconds=(datetime.now(UTC) - state.started_at).total_seconds(),
            tracks=[ts.track for ts in state.tracks.values() if ts.wrote_packet],
            format=state.config.format,
            size_bytes=size_bytes,
        )

    def _finish(self, state: _RecordingState) -> None:
        try:
            if not state.owns_file and any(t.pending for t in state.tracks.values()):
                self._start_encoding(state)
            for ts in state.tracks.values():
                self._flush_track(state, ts)
        finally:
            if state.container is not None:
                state.container.close()
                state.container = None

    def _flush_track(self, state: _RecordingState, ts: _TrackState) -> None:
        if ts.stream is None:
            return
        if ts.decoder is not None:
            try:
                for frame in ts.decoder.decode(None):
                    self._mux_video_frame(state, ts, frame, None)
            except Exception:
                logger.warning("Decoder flush failed for track %s", ts.track.id, exc_info=True)
            ts.decoder = None
        try:
            if ts.frame_count:
                for packet in ts.stream.encode(None):
                    state.container.mux(packet)
                    ts.wrote_packet = True
        except Exception:
            logger.warning("Encoder flush failed for track %s", ts.track.id, exc_info=True)
        finally:
            ts.stream = None

    @staticmethod
    def _store_at_rest(state: _RecordingState) -> tuple[str, int]:
        """Hand the finished file to the configured encryption (RFC §17.6).

        Returns the stored file's path and size. Without ``encryption`` the
        storage was declared encrypted and the file stays as written. A file
        the cipher could not encrypt is deleted, and no path is returned.
        """
        if not state.owns_file:
            return ("", 0) if os.path.exists(state.path) else (state.path, 0)
        if not os.path.exists(state.path):
            return "", 0
        path: str | None = state.path
        if state.config.encryption is not None:
            path = encrypt_finished_recording(state.config.encryption, state.path)
        if path is None:
            return "", 0
        return path, os.path.getsize(path) if os.path.exists(path) else 0

    # -- track management ----------------------------------------------------

    def on_track_added(self, handle: MediaRecordingHandle, track: RecordingTrack) -> None:
        state = self._recordings.get(handle.id)
        if state is None:
            return
        with state.lock:
            if state.closed:
                return
            if state.owns_file:
                logger.warning(
                    "Late track %s (%s) cannot be recorded after the container header",
                    track.id,
                    track.kind,
                )
                return
            if track.kind not in {"audio", "video", "screen_share"}:
                raise ValueError("Unsupported recording track")
            ts = _TrackState(track=track)
            if track.kind == "audio":
                ts.audio = audio_track_format(track)
            state.tracks[track.id] = ts

        logger.debug("Track registered: %s (%s)", track.id, track.kind)

    def on_track_removed(self, handle: MediaRecordingHandle, track: RecordingTrack) -> None:
        state = self._recordings.get(handle.id)
        if state is None:
            return
        with state.lock:
            ts = state.tracks.get(track.id)
            if state.closed or ts is None or ts.ended:
                return
            ts.ended = True
            if state.encoding_started:
                self._flush_track(state, ts)
            elif not ts.pending:
                del state.tracks[track.id]
                if self._all_tracks_ready(state) and any(t.pending for t in state.tracks.values()):
                    self._start_encoding(state)

    # -- data ingestion ------------------------------------------------------

    def on_data(
        self,
        handle: MediaRecordingHandle,
        track: RecordingTrack,
        data: bytes,
        timestamp_ms: float | None,
    ) -> None:
        state = self._recordings.get(handle.id)
        if state is None:
            return

        with state.lock:
            ts = state.tracks.get(track.id)
            if state.closed or ts is None or ts.ended or not data:
                return

            if timestamp_ms is not None and not math.isfinite(timestamp_ms):
                raise ValueError("Invalid recording timestamp")
            payload = _Payload(
                data,
                timestamp_ms,
                codec=track.codec or ts.track.codec,
                width=track.width or ts.track.width,
                height=track.height or ts.track.height,
            )
            if not state.encoding_started:
                if state.owns_file:
                    raise RuntimeError("Room recording header failed")
                self._hold(ts, payload)
                if self._all_tracks_ready(state):
                    logger.info(
                        "Encoding started: %d tracks, pending=%s",
                        len(state.tracks),
                        {tid: len(t.pending) for tid, t in state.tracks.items()},
                    )
                    self._start_encoding(state)
                return

            self._encode_frame(state, ts, payload)
            ts.frame_count += 1

    # -- internal helpers ----------------------------------------------------

    def _hold(self, ts: _TrackState, payload: _Payload) -> None:
        """Keep media that comes before every track of the file is known."""
        if ts.track.kind in {"video", "screen_share"}:
            ts.track.codec = ts.track.codec or payload.codec
            ts.track.width = ts.track.width or payload.width
            ts.track.height = ts.track.height or payload.height
        if ts.first_ms is None:
            ts.first_ms = payload.timestamp_ms
        if ts.track.codec in ENCODED_VIDEO_CODECS and not self._track_ready(ts):
            if not self._learn_size(ts, payload.data):
                return
            del ts.pending[: -(_MAX_PACKETS_BEFORE_A_PICTURE - 1)]
        ts.pending.append(payload)

    def _learn_size(self, ts: _TrackState, data: bytes) -> bool:
        """Read a compressed track's next packet for its size; whether to keep it."""
        if ts.probe is None:
            ts.probe = EncodedSizeProbe(self._av, ts.track.codec)
        needed = ts.probe.read(data)
        if ts.probe.size is not None:
            ts.track.width, ts.track.height = ts.probe.size
            ts.probe = None
        return needed

    @staticmethod
    def _track_ready(ts: _TrackState) -> bool:
        if ts.track.kind == "audio" or (ts.track.width and ts.track.height):
            return True
        if ts.track.codec in ENCODED_VIDEO_CODECS:
            return False
        return bool(ts.track.codec or ts.pending)

    def _all_tracks_ready(self, state: _RecordingState) -> bool:
        return all(self._track_ready(ts) for ts in state.tracks.values())

    def _start_encoding(self, state: _RecordingState) -> None:
        # At shutdown write the available tracks even if one camera never started.
        if state.closed:
            state.tracks = {
                key: ts for key, ts in state.tracks.items() if ts.pending and self._track_ready(ts)
            }
        if not state.tracks:
            return
        # Disable strict interleaving — video encoders (libx264) buffer
        # frames, so audio can advance well ahead before any video packets
        # are produced.  Without this, the MP4 muxer rejects audio with
        # EINVAL once the interleave gap exceeds ~1 second.
        fd = os.open(state.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        state.owns_file = True
        os.close(fd)
        state.container = self._av.open(
            state.path,
            mode="w",
            options={"max_interleave_delta": "0"},
        )
        for ts in state.tracks.values():
            ts.stream = create_stream(state.container, ts.track, state.config)
            if ts.track.kind in {"video", "screen_share"}:
                ts.video_fps = state.config.video_fps

        state.encoding_started = True

        # Use one origin for all streams. Discard microphone pre-roll from
        # before the last source (typically the camera) became ready.
        began = [ts.first_ms for ts in state.tracks.values() if ts.first_ms is not None]
        sync_t0 = max(began, default=time.monotonic() * 1000)
        for ts in state.tracks.values():
            ts.t0_ms = sync_t0
        pending_counts = {ts.track.id: len(ts.pending) for ts in state.tracks.values()}
        logger.info(
            "Encoding started: pending=%s",
            pending_counts,
        )

        # Flush buffered frames, dropping audio captured before sync_t0.
        for ts in state.tracks.values():
            if ts.stream is None:
                ts.pending.clear()
                continue
            for payload in ts.pending:
                # Drop audio frames from before the sync point
                at = payload.timestamp_ms
                if ts.track.kind == "audio" and at is not None and at < sync_t0:
                    continue
                try:
                    self._encode_frame(state, ts, payload)
                    ts.frame_count += 1
                except Exception:
                    logger.error(
                        "Flush failed for track %s at frame %d — skipping",
                        ts.track.id,
                        ts.frame_count,
                        exc_info=True,
                    )
                    # Skip this frame, keep flushing — one corrupt packet
                    # must not drop every subsequent buffered frame.
                    continue
            ts.pending.clear()
            if ts.ended:
                self._flush_track(state, ts)

    def _encode_frame(self, state: _RecordingState, ts: _TrackState, payload: _Payload) -> None:
        if ts.track.kind in {"video", "screen_share"}:
            self._write_video(state, ts, payload)
        elif ts.track.kind == "audio":
            self._write_audio(state, ts, payload.data, payload.timestamp_ms)

    def _write_video(self, state: _RecordingState, ts: _TrackState, payload: _Payload) -> None:
        if ts.stream is None:
            return
        if payload.codec in ENCODED_VIDEO_CODECS:
            self._write_encoded_video(state, ts, payload)
        else:
            self._write_raw_video(state, ts, payload)

    def _write_raw_video(self, state: _RecordingState, ts: _TrackState, payload: _Payload) -> None:
        from roomkit.video.pipeline._pixels import raw_image
        from roomkit.video.video_frame import VideoFrame

        codec = payload.codec or "raw_rgb24"
        width, height = raw_picture_size(payload.data, codec, payload.width, payload.height)
        frame = raw_image(VideoFrame(data=payload.data, codec=codec, width=width, height=height))
        # The encoder scales a picture that is not of the stream's size.
        self._mux_video_frame(state, ts, frame, payload.timestamp_ms)

    @staticmethod
    def _mux_video_frame(
        state: _RecordingState, ts: _TrackState, frame: Any, timestamp_ms: float | None
    ) -> None:
        frame.pts = compute_pts(
            timestamp_ms,
            ts.t0_ms,
            ts.video_fps,
            ts.last_pts,
            ts.frame_count,
        )
        ts.last_pts = frame.pts
        safe_mux(
            ts.stream,
            state.container,
            frame,
            ts,
            state.path,
            label=ts.track.codec or "raw_rgb24",
        )

    def _write_encoded_video(
        self, state: _RecordingState, ts: _TrackState, payload: _Payload
    ) -> None:
        if ts.decoder is None:
            ts.decoder = self._av.CodecContext.create(payload.codec, "r")

        # Each data blob is a single NAL from RTP depacketization
        raw = h264_annex_b(payload.data) if payload.codec == "h264" else payload.data
        try:
            decoded_frames = ts.decoder.decode(self._av.Packet(raw))
        except Exception:
            logger.debug("Decode error for track %s", ts.track.id)
            return

        for decoded_frame in decoded_frames:
            self._mux_video_frame(state, ts, decoded_frame, payload.timestamp_ms)

    def _write_audio(
        self,
        state: _RecordingState,
        ts: _TrackState,
        data: bytes,
        timestamp_ms: float | None,
    ) -> None:
        import numpy as np

        stream = ts.stream
        audio = ts.audio
        if stream is None or audio is None:
            return

        samples = np.frombuffer(data, dtype=audio.dtype).reshape(1, -1)
        if audio.shifts_to_unsigned:
            # The offset between the two scales is where each of them puts zero.
            samples = (samples.astype(np.int16) + audio.silence).astype(audio.buffer_dtype)
        # Per channel, which is what a PTS counts. Interleaved samples counted
        # whole make a stereo track twice as long as it was and twice as fast.
        num_samples = len(samples[0]) // audio.channels

        # Where this frame should start (wall-clock position for A/V sync).
        if timestamp_ms is not None:
            wall_pos = max(round((timestamp_ms - ts.t0_ms) / 1000.0 * stream.rate), 0)
        else:
            wall_pos = ts.audio_end

        # PTS = max(wall_clock, audio_cursor).
        # - Normal: wall_pos ≈ audio_end → follows wall-clock (A/V sync).
        # - Burst:  wall_pos < audio_end → sample-rate spacing (AAC safe).
        # - After burst: wall_pos > audio_end → snaps back to clock.
        # - Gap:    wall_pos >> audio_end → silence injected first.
        pts = max(wall_pos, ts.audio_end)

        # Inject silence for large gaps so the AAC encoder flushes.
        gap = pts - ts.audio_end
        if gap > stream.rate // 10:  # > 100 ms
            self._write_silence(state, ts, gap)

        frame = self._av.audio.frame.AudioFrame.from_ndarray(
            samples,
            format=audio.sample_format,
            layout=audio.layout,
        )
        frame.sample_rate = stream.rate
        frame.pts = max(wall_pos, ts.audio_end)
        ts.audio_end = frame.pts + num_samples
        ts.last_pts = frame.pts
        safe_mux(
            stream,
            state.container,
            frame,
            ts,
            state.path,
            label="audio",
        )

    def _write_silence(
        self,
        state: _RecordingState,
        ts: _TrackState,
        num_samples: int,
    ) -> None:
        """Inject silence frames to fill a gap in the audio stream."""
        import numpy as np

        stream = ts.stream
        audio = ts.audio
        if stream is None or audio is None:
            return
        chunk = min(num_samples, stream.rate)
        remaining = num_samples
        while remaining > 0:
            n = min(remaining, chunk)
            silence = np.full((1, n * audio.channels), audio.silence, dtype=audio.buffer_dtype)
            frame = self._av.audio.frame.AudioFrame.from_ndarray(
                silence,
                format=audio.sample_format,
                layout=audio.layout,
            )
            frame.sample_rate = stream.rate
            frame.pts = ts.audio_end
            ts.audio_end += n
            ts.last_pts = frame.pts
            if not safe_mux(
                stream,
                state.container,
                frame,
                ts,
                state.path,
                label="audio",
            ):
                break
            remaining -= n

    def close(self) -> None:
        for handle_id in list(self._recordings):
            try:
                self.on_recording_stop(MediaRecordingHandle(id=handle_id, room_id=""))
            except Exception:
                logger.exception("Failed to close room recording %s", handle_id)
