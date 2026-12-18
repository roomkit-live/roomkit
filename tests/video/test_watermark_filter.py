"""Tests for WatermarkFilter (video/pipeline/filter/watermark.py)."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tests.private_module import load_private_copy


def _build_mock_cv2() -> MagicMock:
    """Build a mock cv2 module with required constants."""
    cv2 = MagicMock()
    cv2.FONT_HERSHEY_SIMPLEX = 0
    cv2.LINE_AA = 16
    cv2.getTextSize.return_value = ((50, 10), 3)
    return cv2


def _build_mock_numpy() -> MagicMock:
    """Build a mock numpy module."""
    np = MagicMock()
    np.uint8 = "uint8"
    arr = MagicMock()
    arr.tobytes.return_value = b"\x00" * (4 * 4 * 3)
    arr.copy.return_value = arr
    np.frombuffer.return_value = MagicMock(reshape=MagicMock(return_value=arr))
    return np


class TestWatermarkFilter:
    def test_constructor_and_name(self) -> None:
        mock_cv2 = _build_mock_cv2()
        mock_np = _build_mock_numpy()
        fakes = {"cv2": mock_cv2, "numpy": mock_np}
        with patch.dict(sys.modules, fakes):
            mod = load_private_copy("roomkit.video.pipeline.filter.watermark", fakes)
            wm = mod.WatermarkFilter(text="TEST", position="top-left")
            assert wm.name == "watermark"

    def test_invalid_position_raises(self) -> None:
        mock_cv2 = _build_mock_cv2()
        mock_np = _build_mock_numpy()
        fakes = {"cv2": mock_cv2, "numpy": mock_np}
        with patch.dict(sys.modules, fakes):
            mod = load_private_copy("roomkit.video.pipeline.filter.watermark", fakes)
            with pytest.raises(ValueError, match="position must be one of"):
                mod.WatermarkFilter(position="invalid")

    def test_resolve_text_timestamp(self) -> None:
        mock_cv2 = _build_mock_cv2()
        mock_np = _build_mock_numpy()
        fakes = {"cv2": mock_cv2, "numpy": mock_np}
        with patch.dict(sys.modules, fakes):
            mod = load_private_copy("roomkit.video.pipeline.filter.watermark", fakes)
            wm = mod.WatermarkFilter(text="Time: {timestamp}")
            # Use a mock frame with .sequence
            frame = SimpleNamespace(sequence=42, codec="raw_rgb24", is_raw=True)
            result = wm._resolve_text(frame)
            assert "{timestamp}" not in result
            assert "Time:" in result

    def test_resolve_text_frame_number(self) -> None:
        mock_cv2 = _build_mock_cv2()
        mock_np = _build_mock_numpy()
        fakes = {"cv2": mock_cv2, "numpy": mock_np}
        with patch.dict(sys.modules, fakes):
            mod = load_private_copy("roomkit.video.pipeline.filter.watermark", fakes)
            wm = mod.WatermarkFilter(text="Frame {frame}")
            frame = SimpleNamespace(sequence=99, codec="raw_rgb24", is_raw=True)
            result = wm._resolve_text(frame)
            assert result == "Frame 99"

    def test_passthrough_for_non_raw_rgb24(self) -> None:
        mock_cv2 = _build_mock_cv2()
        mock_np = _build_mock_numpy()
        fakes = {"cv2": mock_cv2, "numpy": mock_np}
        with patch.dict(sys.modules, fakes):
            mod = load_private_copy("roomkit.video.pipeline.filter.watermark", fakes)
            wm = mod.WatermarkFilter()
            frame = SimpleNamespace(
                data=b"\x00" * 100,
                codec="h264",
                is_raw=False,
                width=10,
                height=10,
            )
            ctx = mod.FilterContext()
            result = wm.filter(frame, ctx)
            assert result is frame  # Should pass through unchanged


def test_watermark_keeps_rgb_channels_and_frame_attributes() -> None:
    from roomkit.video.pipeline import FilterContext, WatermarkFilter
    from roomkit.video.video_frame import VideoFrame

    cv2 = _build_mock_cv2()
    with patch.dict(sys.modules, {"cv2": cv2, "numpy": _build_mock_numpy()}):
        mark = WatermarkFilter(color=(10, 20, 30), bg_color=(220, 0, 5))

    frame = VideoFrame(
        bytes(4 * 4 * 3), codec="raw_rgb24", width=4, height=4, metadata={"source": "camera"}
    )
    result = mark.filter(frame, FilterContext())
    assert cv2.rectangle.call_args.args[3] == (220, 0, 5)
    assert cv2.putText.call_args.args[5] == (10, 20, 30)
    assert result.metadata == frame.metadata


def test_watermark_after_censoring_reaches_only_the_replaced_pixels() -> None:
    pytest.importorskip("cv2")
    from roomkit.video.pipeline import (
        CensorVideoFilter,
        VideoPipeline,
        VideoPipelineConfig,
        WatermarkFilter,
    )
    from roomkit.video.video_frame import VideoFrame
    from roomkit.video.vision import VisionResult

    pipeline = VideoPipeline(
        VideoPipelineConfig(
            filters=[
                CensorVideoFilter({"person"}),
                WatermarkFilter("TEST", position="top-left", bg_color=(255, 0, 0)),
            ]
        )
    )
    frame = VideoFrame(
        b"\xff" * (320 * 160 * 3),
        codec="raw_rgb24",
        width=320,
        height=160,
        metadata={"source": "camera"},
    )
    pipeline.update_filter_context("a", VisionResult(description="", labels=["Person"]))
    blocked = pipeline.process_inbound("a", frame)
    visible = pipeline.process_inbound("b", frame)
    assert blocked is not None and visible is not None
    offset = 3 * (8 * 320 + 8)
    for result in (blocked, visible):
        assert result.data[offset : offset + 3] == b"\xff\x00\x00"
        assert result.metadata == frame.metadata
    assert blocked.data[-3:] == bytes(3)
    assert visible.data[-3:] == b"\xff" * 3
