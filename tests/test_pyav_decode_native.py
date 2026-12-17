"""Real codec regressions: first keyframe, interleaved sources and session reset."""

from __future__ import annotations

from fractions import Fraction

import pytest

from roomkit.video.pipeline.config import VideoPipelineConfig
from roomkit.video.pipeline.decoder.pyav import PyAVVideoDecoder
from roomkit.video.pipeline.engine import VideoPipeline
from roomkit.video.video_frame import VideoFrame


def encoded_sequence(value: int) -> list[VideoFrame]:
    av = pytest.importorskip("av")
    np = pytest.importorskip("numpy")
    codec = av.CodecContext.create("libx264", "w")
    codec.width = codec.height = 32
    codec.pix_fmt = "yuv420p"
    codec.time_base = Fraction(1, 25)
    codec.options = {
        "preset": "ultrafast",
        "tune": "zerolatency",
        "x264-params": "keyint=30:scenecut=0",
    }
    frames = []
    for index in range(4):
        raw = av.VideoFrame.from_ndarray(
            np.full((32, 32, 3), value, dtype=np.uint8), format="rgb24"
        )
        raw.pts = index
        for packet in codec.encode(raw):
            frames.append(
                VideoFrame(
                    data=bytes(packet),
                    keyframe=packet.is_keyframe,
                    sequence=index,
                    width=32,
                    height=32,
                )
            )
    assert len(frames) == 4
    assert [frame.keyframe for frame in frames] == [True, False, False, False]
    return frames


def test_first_keyframe_enables_following_p_frames() -> None:
    decoder = PyAVVideoDecoder()
    frames = encoded_sequence(90)
    try:
        for frame in frames:
            result = decoder.decode(frame)
            assert result is not None
            assert abs(sum(result.data) / len(result.data) - 90) < 5
        decoder.reset()
        assert decoder.decode(frames[1]) is None
        assert decoder.decode(frames[0]) is not None
        assert decoder.decode(frames[1]) is not None
    finally:
        decoder.close()


def test_interleaved_sources_and_reset_are_isolated() -> None:
    pipeline = VideoPipeline(VideoPipelineConfig(decoder=PyAVVideoDecoder()))
    first, second = encoded_sequence(40), encoded_sequence(200)
    try:
        assert pipeline.process_inbound("a", first[0]) is not None
        assert pipeline.process_inbound("b", second[1]) is None
        assert pipeline.process_inbound("b", second[0]) is not None
        for index in (1, 2):
            for sid, frames, expected in (("a", first, 40), ("b", second, 200)):
                result = pipeline.process_inbound(sid, frames[index])
                assert result is not None
                assert abs(sum(result.data) / len(result.data) - expected) < 5
        pipeline.reset("a")
        assert pipeline.process_inbound("a", first[3]) is None
        assert pipeline.process_inbound("b", second[3]) is not None
    finally:
        pipeline.close()


def test_single_nal_delta_frames_use_the_same_stream_as_the_keyframe() -> None:
    from dataclasses import replace

    from roomkit.video._annexb import access_unit, nal_units

    frames = encoded_sequence(90)
    decoder = PyAVVideoDecoder()
    try:
        assert decoder.decode(frames[0]) is not None
        for delta in frames[1:]:
            units = nal_units(delta.data)
            assert len(units) == 1
            assert decoder.decode(replace(delta, data=access_unit(units))) is not None
    finally:
        decoder.close()


@pytest.mark.parametrize("codec", ["raw_rgb24", "raw_bgr24", "raw_yuv420p", "raw_nv12"])
def test_encoder_preserves_red_in_each_pixel_layout(codec: str) -> None:
    pytest.importorskip("av")
    pytest.importorskip("numpy")
    from roomkit.video._annexb import access_unit
    from roomkit.video.pipeline.encoder.pyav import PyAVVideoEncoder

    area = 68 * 36
    data = {
        "raw_rgb24": bytes([255, 0, 0]) * area,
        "raw_bgr24": bytes([0, 0, 255]) * area,
        "raw_yuv420p": bytes([81]) * area + bytes([90]) * (area // 4) + bytes([240]) * (area // 4),
        "raw_nv12": bytes([81]) * area + bytes([90, 240]) * (area // 4),
    }[codec]
    source = VideoFrame(codec=codec, width=68, height=36, data=data)
    encoder = PyAVVideoEncoder()
    decoder = PyAVVideoDecoder()
    try:
        encoded = VideoFrame(data=access_unit(encoder.encode(source)), keyframe=True)
        result = decoder.decode(encoded)
        assert result is not None
        assert (result.width, result.height) == (68, 36)
        red, green, blue = result.data[:3]
        assert red > 230 and green < 20 and blue < 20
    finally:
        decoder.close()
        encoder.close()


def test_encoder_restarts_with_a_keyframe_after_reset_and_flush() -> None:
    pytest.importorskip("av")
    pytest.importorskip("numpy")
    from roomkit.video.pipeline.encoder.pyav import PyAVVideoEncoder

    source = VideoFrame(codec="raw_rgb24", width=64, height=32, data=bytes(64 * 32 * 3))
    encoder = PyAVVideoEncoder()
    try:
        assert encoder.encode(source)
        encoder.reset()
        assert any(nal[0] & 31 == 5 for nal in encoder.encode(source))
        assert encoder.flush() == []
        assert encoder.flush() == []
        assert any(nal[0] & 31 == 5 for nal in encoder.encode(source))
    finally:
        encoder.close()
