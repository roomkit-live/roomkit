"""Tests for PyAV video recorder — H.264 encoding via FFmpeg."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

av = pytest.importorskip("av", reason="av (PyAV) not installed")
np = pytest.importorskip("numpy", reason="numpy not installed")

from roomkit_providers.video._recorder import _pick_codec  # noqa: E402

from roomkit.recorder.base import safe_filename  # noqa: E402
from roomkit.video.base import VideoSession  # noqa: E402
from roomkit.video.recorder.base import VideoRecordingConfig  # noqa: E402
from roomkit.video.recorder.pyav import PyAVVideoRecorder  # noqa: E402
from roomkit.video.video_frame import VideoFrame  # noqa: E402


def _make_session(sid: str = "sess-1") -> VideoSession:
    return VideoSession(id=sid, room_id="r1", participant_id="u1", channel_id="v1")


def _make_raw_frame(
    width: int = 320,
    height: int = 240,
    codec: str = "raw_rgb24",
) -> VideoFrame:
    """Create a raw RGB/BGR frame with random pixel data."""
    data = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8).tobytes()
    return VideoFrame(data=data, codec=codec, width=width, height=height)


class TestSafeFilename:
    def test_alphanumeric_unchanged(self) -> None:
        assert safe_filename("abc123") == "abc123"

    def test_special_chars_replaced(self) -> None:
        assert safe_filename("a/b:c") == "a_b_c"

    def test_hyphens_preserved(self) -> None:
        assert safe_filename("my-session") == "my-session"


class TestPickCodec:
    def test_explicit_codec(self) -> None:
        config = VideoRecordingConfig(codec="libx264")
        assert _pick_codec(config, av) == "libx264"

    def test_auto_resolves(self) -> None:
        config = VideoRecordingConfig(codec="auto")
        result = _pick_codec(config, av)
        assert result in ("libx264", "h264_nvenc")


class TestPyAVVideoRecorder:
    @pytest.mark.parametrize("codec", ["raw_yuv420p", "raw_nv12"])
    def test_planar_frames_are_decodable(self, tmp_path: Path, codec: str) -> None:
        recorder = PyAVVideoRecorder()
        config = VideoRecordingConfig(storage=str(tmp_path), codec="libx264")
        handle = recorder.start(_make_session(), config)
        # An encoded packet before the first raw frame must not set the dimensions.
        recorder.tap_frame(handle, VideoFrame(data=b"encoded", width=320, height=240))
        area = 68 * 36
        chroma = (
            bytes([90]) * (area // 4) + bytes([240]) * (area // 4)
            if codec == "raw_yuv420p"
            else bytes([90, 240]) * (area // 4)
        )
        frame = VideoFrame(data=bytes([81]) * area + chroma, codec=codec, width=68, height=36)
        for _ in range(3):
            recorder.tap_frame(handle, frame)
        result = recorder.stop(handle)
        assert result.frame_count == 3
        with av.open(result.url) as video:
            images = list(video.decode(video=0))
        assert len(images) == 3
        for image in images:
            assert (image.width, image.height) == (68, 36)
            red, green, blue = image.to_ndarray(format="rgb24")[0, 0]
            assert red > 230 and green < 20 and blue < 20

    @pytest.mark.parametrize("codec", ["raw_rgb24", "raw_yuv420p", "raw_nv12"])
    @pytest.mark.parametrize(("width", "height"), [(65, 49), (64, 49), (65, 48)])
    def test_an_odd_sized_camera_is_recorded_to_the_even_size(
        self, tmp_path: Path, codec: str, width: int, height: int
    ) -> None:
        """H.264 has no odd 4:2:0 size: the file takes the even one below."""
        area, chroma = width * height, ((width + 1) // 2) * ((height + 1) // 2)
        red = {
            "raw_rgb24": bytes([255, 0, 0]) * area,
            "raw_yuv420p": bytes([81]) * area + bytes([90]) * chroma + bytes([240]) * chroma,
            "raw_nv12": bytes([81]) * area + bytes([90, 240]) * chroma,
        }[codec]
        recorder = PyAVVideoRecorder()
        config = VideoRecordingConfig(storage=str(tmp_path), codec="libx264")
        handle = recorder.start(_make_session(), config)
        recorder.tap_frame(handle, VideoFrame(data=red, codec=codec, width=width, height=height))
        result = recorder.stop(handle)
        with av.open(result.url) as video:
            (image,) = video.decode(video=0)
        assert (image.width, image.height) == (64, 48)
        pixels = image.to_ndarray(format="rgb24")
        assert pixels[..., 0].min() > 230 and pixels[..., 1:].max() < 20

    def test_simultaneous_recordings_keep_both_files(self, tmp_path: Path) -> None:
        recorder = PyAVVideoRecorder()
        config = VideoRecordingConfig(storage=str(tmp_path), codec="libx264")
        handles = [
            recorder.start(_make_session(f"same-session-key-{index}"), config)
            for index in range(2)
        ]
        for handle in handles:
            recorder.tap_frame(handle, _make_raw_frame())
        recorder.close()
        assert handles[0].path != handles[1].path
        for handle in handles:
            assert handle.id in Path(handle.path).stem
            with av.open(handle.path) as video:
                assert len(list(video.decode(video=0))) == 1

    def test_auto_falls_back_when_nvenc_cannot_open(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from types import SimpleNamespace
        from typing import Any

        import roomkit_providers.video._recorder as provider

        # Simulate a build listing NVENC on a machine without a usable device.
        monkeypatch.setattr(provider, "_pick_codec", lambda *_: "h264_nvenc")
        create_stream = provider._create_stream

        def no_gpu() -> None:
            raise av.error.ExternalError(1, "no device")

        def create(av_mod: Any, path: str, codec: str, fps: float) -> tuple[Any, Any]:
            if codec != "h264_nvenc":
                return create_stream(av_mod, path, codec, fps)
            context = SimpleNamespace(is_open=False, open=no_gpu)
            return SimpleNamespace(close=lambda: None), SimpleNamespace(codec_context=context)

        monkeypatch.setattr(provider, "_create_stream", create)
        recorder = PyAVVideoRecorder()
        handle = recorder.start(_make_session(), VideoRecordingConfig(storage=str(tmp_path)))
        recorder.tap_frame(handle, _make_raw_frame())
        result = recorder.stop(handle)
        with av.open(result.url) as video:
            assert len(list(video.decode(video=0))) == 1
        explicit = recorder.start(
            _make_session(), VideoRecordingConfig(storage=str(tmp_path), codec="h264_nvenc")
        )
        with pytest.raises(av.error.ExternalError):
            recorder.tap_frame(explicit, _make_raw_frame())
        recorder.close()

    def test_name(self) -> None:
        recorder = PyAVVideoRecorder()
        assert recorder.name == "PyAVVideoRecorder"

    def test_start_creates_handle(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            real_tmpdir = os.path.realpath(tmpdir)
            recorder = PyAVVideoRecorder()
            session = _make_session()
            config = VideoRecordingConfig(storage=tmpdir, codec="libx264")

            handle = recorder.start(session, config)
            assert handle.state == "recording"
            assert handle.session_id == "sess-1"
            assert handle.path.startswith(real_tmpdir)
            assert handle.path.endswith(".mp4")

            recorder.close()

    def test_start_stop_empty(self) -> None:
        """Start and stop with no frames produces a valid result."""
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder = PyAVVideoRecorder()
            session = _make_session()
            config = VideoRecordingConfig(storage=tmpdir, codec="libx264")

            handle = recorder.start(session, config)
            result = recorder.stop(handle)

            assert handle.state == "stopped"
            assert result.id == handle.id
            assert result.frame_count == 0

    def test_record_rgb_frames(self) -> None:
        """Record raw RGB frames to H.264 MP4."""
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder = PyAVVideoRecorder()
            session = _make_session()
            config = VideoRecordingConfig(
                storage=tmpdir,
                codec="libx264",
                fps=10.0,
            )

            handle = recorder.start(session, config)

            for _ in range(10):
                recorder.tap_frame(handle, _make_raw_frame(codec="raw_rgb24"))

            result = recorder.stop(handle)

            assert result.frame_count == 10
            assert result.format == "mp4"
            assert result.size_bytes > 0
            assert os.path.exists(result.url)

    def test_record_bgr_frames(self) -> None:
        """Record raw BGR frames to H.264 MP4."""
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder = PyAVVideoRecorder()
            session = _make_session()
            config = VideoRecordingConfig(storage=tmpdir, codec="libx264")

            handle = recorder.start(session, config)
            for _ in range(5):
                recorder.tap_frame(handle, _make_raw_frame(codec="raw_bgr24"))
            result = recorder.stop(handle)

            assert result.frame_count == 5
            assert result.size_bytes > 0

    def test_encoded_frames_skipped(self) -> None:
        """Encoded frames (h264) are skipped — only raw frames are written."""
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder = PyAVVideoRecorder()
            session = _make_session()
            config = VideoRecordingConfig(storage=tmpdir, codec="libx264")

            handle = recorder.start(session, config)
            encoded = VideoFrame(data=b"\x00" * 100, codec="h264")
            recorder.tap_frame(handle, encoded)
            result = recorder.stop(handle)

            assert result.frame_count == 0

    def test_tap_frame_unknown_handle(self) -> None:
        """tap_frame with unknown handle is a no-op."""
        from roomkit.video.recorder.base import VideoRecordingHandle

        recorder = PyAVVideoRecorder()
        handle = VideoRecordingHandle(id="nonexistent", session_id="x")
        recorder.tap_frame(handle, _make_raw_frame())
        assert recorder._active == {}

    def test_tap_frame_after_stop_is_noop(self) -> None:
        """Late-arriving frame after stop must not raise."""
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder = PyAVVideoRecorder()
            config = VideoRecordingConfig(storage=tmpdir, codec="libx264")
            handle = recorder.start(_make_session(), config)
            result = recorder.stop(handle)
            assert result.frame_count == 0
            # Frame arrives after stop — should be silently ignored
            recorder.tap_frame(handle, _make_raw_frame())
            assert recorder._active == {}

    def test_close_flushes_active(self) -> None:
        """close() flushes and finalizes all active recordings."""
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder = PyAVVideoRecorder()
            config = VideoRecordingConfig(storage=tmpdir, codec="libx264")

            h1 = recorder.start(_make_session("s1"), config)
            h2 = recorder.start(_make_session("s2"), config)

            recorder.tap_frame(h1, _make_raw_frame())
            recorder.tap_frame(h2, _make_raw_frame())

            recorder.close()

            assert os.path.exists(h1.path)
            assert os.path.exists(h2.path)
            assert os.path.getsize(h1.path) > 0
            assert os.path.getsize(h2.path) > 0

    @pytest.mark.parametrize(
        ("storage", "refusal"),
        [
            # A path where normpath still contains '..' (relative traversal)
            ("recordings/../../etc", "must not contain"),
            # A URL is no directory: it was read as ./s3:/recordings (RMK-2030)
            ("s3://recordings", "not a URL"),
        ],
    )
    def test_a_storage_that_is_no_directory_is_rejected(
        self, storage: str, refusal: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A storage with '..' components, or a URL, is rejected and creates nothing."""
        monkeypatch.chdir(tmp_path)
        recorder = PyAVVideoRecorder()
        session = _make_session()
        config = VideoRecordingConfig(storage=storage)
        with pytest.raises(ValueError, match=refusal):
            recorder.start(session, config)
        assert list(tmp_path.iterdir()) == []

    def test_mp4v_format_normalized(self) -> None:
        """Legacy 'mp4v' format is normalized to 'mp4'."""
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder = PyAVVideoRecorder()
            session = _make_session()
            config = VideoRecordingConfig(
                storage=tmpdir,
                format="mp4v",
                codec="libx264",
            )

            handle = recorder.start(session, config)
            assert handle.path.endswith(".mp4")
            recorder.close()

    def test_default_storage_uses_cwd(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When no storage path, defaults to ./recordings."""
        with tempfile.TemporaryDirectory() as tmpdir:
            real_tmpdir = os.path.realpath(tmpdir)
            monkeypatch.chdir(tmpdir)
            recorder = PyAVVideoRecorder()
            session = _make_session()
            config = VideoRecordingConfig(codec="libx264")

            handle = recorder.start(session, config)
            expected_dir = os.path.join(real_tmpdir, "recordings")
            assert handle.path.startswith(expected_dir)
            recorder.close()
