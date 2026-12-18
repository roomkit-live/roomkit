"""RecordingMixin — room-level media recording wiring."""

from __future__ import annotations

import array
import logging
import threading
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from roomkit.channels.voice import VoiceChannel
    from roomkit.recorder._room_recorder_manager import RoomRecorderManager
    from roomkit.recorder.base import RecordingTrack
    from roomkit.video.video_frame import VideoFrame
    from roomkit.voice.base import VoiceSession

logger = logging.getLogger("roomkit.recorder")


def _track_as_sent(track: RecordingTrack, frame: VideoFrame) -> RecordingTrack:
    """*track*, or a copy of it described as *frame* is once the camera changed.

    A recorder reads media only through the track it comes with (RFC §12.11),
    and a camera turned to portrait sends as many bytes as before. An encoded
    frame tells no size: the recorder reads it from the bitstream.
    """
    size = (track.width, track.height) if frame.is_encoded else (frame.width, frame.height)
    if (frame.codec, *size) == (track.codec, track.width, track.height):
        return track
    return replace(track, codec=frame.codec, width=size[0], height=size[1])


@runtime_checkable
class RecordingHost(Protocol):
    """Contract: capabilities a host class must provide for RecordingMixin.

    Attributes provided by the host's ``__init__``:
        _room_recorder_mgr: Manager that coordinates room-level media recorders.
    """

    _room_recorder_mgr: RoomRecorderManager


class RecordingMixin:
    """Room-level audio and video recording tap wiring.

    Host contract: :class:`RecordingHost`.
    """

    _room_recorder_mgr: RoomRecorderManager

    @staticmethod
    def _make_audio_track(
        session_id: str,
        channel_id: str,
        participant_id: str | None,
        sample_rate: int = 16000,
    ) -> Any:
        """Create a RecordingTrack for audio."""
        from roomkit.recorder.base import RecordingTrack

        return RecordingTrack(
            id=f"audio:{session_id}",
            kind="audio",
            channel_id=channel_id,
            participant_id=participant_id,
            codec="pcm_s16le",
            sample_rate=sample_rate,
        )

    @staticmethod
    def _make_video_track(
        session_id: str,
        channel_id: str,
        participant_id: str | None,
    ) -> Any:
        """Create a RecordingTrack for video."""
        from roomkit.recorder.base import RecordingTrack

        return RecordingTrack(
            id=f"video:{session_id}",
            kind="video",
            channel_id=channel_id,
            participant_id=participant_id,
        )

    def _wire_audio_recording(
        self,
        room_id: str,
        channel_id: str,
        session: VoiceSession,
        channel: VoiceChannel,
    ) -> None:
        """Wire room-level audio recording tap on a VoiceChannel.

        Recording is opt-out: if the room has recorders, audio is recorded
        by default.  Set ``ChannelRecordingConfig(audio=False)`` on the
        channel to disable.
        """
        if not self._room_recorder_mgr.has_recorders(room_id):
            return
        if channel._recording is not None and not channel._recording.audio:
            return

        sample_rate: int = session.sample_rate if hasattr(session, "sample_rate") else 16000  # ty: ignore[invalid-assignment]
        mgr = self._room_recorder_mgr

        track = self._make_audio_track(
            session.id,
            channel_id,
            session.participant_id,
            sample_rate=sample_rate,
        )
        mgr.on_track_added(room_id, track)

        # Ring buffer for outbound (TTS) audio.  The inbound tap runs on
        # the mic clock (~every 20 ms) and mixes in any pending outbound
        # samples so both directions share a single track / PTS timeline.
        outbound_buf = array.array("h")  # signed 16-bit ring buffer
        buf_lock = threading.Lock()
        max_outbound_samples = sample_rate * 5  # 5 s cap

        # The taps sit on the channel's whole pipeline, which every session of
        # every room on the channel goes through: each takes its session's
        # media only, or a room would record another room's call.
        def _inbound_tap(sess: VoiceSession, frame: Any) -> None:
            if sess is not session:
                return
            data = frame.data
            n_samples = len(data) // 2

            with buf_lock:
                take = min(n_samples, len(outbound_buf))
                if take == 0:
                    # No outbound pending — pass inbound as-is (fast path)
                    mgr.on_data(room_id, track, data, time.monotonic() * 1000)
                    return
                out_samples = outbound_buf[:take]
                del outbound_buf[:take]

            # Mix inbound + outbound using array.array (avoids per-sample struct calls)
            in_arr = array.array("h", data)
            for i in range(take):
                in_arr[i] = max(-32768, min(32767, in_arr[i] + out_samples[i]))
            mgr.on_data(room_id, track, in_arr.tobytes(), time.monotonic() * 1000)

        def _outbound_tap(sess: VoiceSession, data: bytes, sample_rate: int) -> None:
            if sess is not session:
                return
            samples = array.array("h", data)
            with buf_lock:
                outbound_buf.extend(samples)
                overflow = len(outbound_buf) - max_outbound_samples
                if overflow > 0:
                    del outbound_buf[:overflow]

        capture = channel._room_capture(session)
        capture.callback(mgr.on_track_removed, room_id, track)
        if channel._pipeline is not None:
            channel.add_media_tap(_inbound_tap)
            capture.callback(channel._pipeline._remove_processed_frame, _inbound_tap)
        channel.add_outbound_media_tap(_outbound_tap)
        capture.callback(channel._outbound_audio_taps.remove, _outbound_tap)

    def _make_video_recording_tap(
        self,
        room_id: str,
        track: Any,
        session: Any,
    ) -> Any:
        """Build a video recording tap closure for the given room and track.

        The returned callable updates *track* metadata from the frame
        (codec, dimensions) and feeds data to the room recorder manager.
        It takes frames of the original session only: the tap sits on a
        channel or a backend every session goes through. A recorder that
        fails on a frame loses it alone: the failure is logged, once until
        a frame is recorded again, and the frame goes on to the bridge and
        to vision.
        """
        mgr = self._room_recorder_mgr
        failing = False

        def _video_tap(sess: Any, frame: Any) -> None:
            nonlocal failing
            if sess is not session:
                return
            if not track.codec and hasattr(frame, "codec"):
                track.codec = frame.codec
            # Only copy dimensions from raw (uncompressed) frames —
            # encoded frames have meaningless defaults (640x480).
            # The recorder probes actual dimensions from the bitstream.
            if (
                track.width is None
                and hasattr(frame, "width")
                and not getattr(frame, "is_encoded", False)
            ):
                track.width = frame.width
                track.height = frame.height
            try:
                mgr.on_data(
                    room_id, _track_as_sent(track, frame), frame.data, time.monotonic() * 1000
                )
            except Exception:
                if not failing:
                    logger.exception("Room recording failed on a frame of track %s", track.id)
                failing = True
            else:
                failing = False

        return _video_tap

    def _wire_video_recording(
        self,
        room_id: str,
        channel_id: str,
        session: Any,
        channel: Any,
    ) -> None:
        """Wire room-level video recording tap on a VideoChannel.

        Recording is opt-out: if the room has recorders, video is recorded
        by default.  Set ``ChannelRecordingConfig(video=False)`` on the
        channel to disable.
        """
        if not self._room_recorder_mgr.has_recorders(room_id):
            return
        if channel._recording is not None and not channel._recording.video:
            return

        track = self._make_video_track(session.id, channel_id, session.participant_id)
        self._room_recorder_mgr.on_track_added(room_id, track)
        channel._attach_room_recording(
            session,
            self._make_video_recording_tap(room_id, track, session),
            lambda: self._room_recorder_mgr.on_track_removed(room_id, track),
        )

    def _wire_backend_video_recording(
        self,
        room_id: str,
        channel_id: str,
        session: VoiceSession,
        backend: Any,
        channel: VoiceChannel,
    ) -> None:
        """Wire room-level video recording tap directly on a VideoBackend.

        Used for combined A/V backends (e.g. SIPVideoBackend), with their
        ``video`` facet, where video frames come from the backend rather
        than a VideoChannel.
        """
        if not self._room_recorder_mgr.has_recorders(room_id):
            return

        from roomkit.video.backends.av import CallVideoBackend

        video = backend.get_session(session.id)
        if video is None:
            return
        track = self._make_video_track(session.id, channel_id, session.participant_id)
        self._room_recorder_mgr.on_track_added(room_id, track)
        capture = channel._room_capture(session)
        capture.callback(self._room_recorder_mgr.on_track_removed, room_id, track)
        tap = self._make_video_recording_tap(room_id, track, video)
        backend.add_video_tap(tap)
        if isinstance(backend, CallVideoBackend):
            capture.callback(backend._remove_video_tap, tap)

    def _wire_av_video_recording(
        self,
        room_id: str,
        channel_id: str,
        session: VoiceSession,
        channel: Any,
    ) -> None:
        """Wire room-level video recording via AudioVideoChannel tap.

        Recording is opt-out: if the room has recorders, video is recorded
        by default.  Set ``ChannelRecordingConfig(video=False)`` on the
        channel to disable.
        """
        if not self._room_recorder_mgr.has_recorders(room_id):
            return
        if channel._recording is not None and not channel._recording.video:
            return

        video = channel._get_video_session(session.id)
        if video is None:
            return
        track = self._make_video_track(session.id, channel_id, session.participant_id)
        self._room_recorder_mgr.on_track_added(room_id, track)
        capture = channel._room_capture(session)
        capture.callback(self._room_recorder_mgr.on_track_removed, room_id, track)
        tap = self._make_video_recording_tap(room_id, track, video)
        channel.add_video_media_tap(tap)
        capture.callback(channel._video_media_taps.remove, tap)
