"""Tests for TextOverlayRenderer."""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest

from roomkit.video.pipeline.overlay.base import Overlay, OverlayPosition
from tests.private_module import load_private_copy


def _build_mock_cv2() -> MagicMock:
    cv2 = MagicMock()
    cv2.FONT_HERSHEY_SIMPLEX = 0
    cv2.LINE_AA = 16
    cv2.getTextSize = MagicMock(return_value=((100, 20), 5))
    cv2.putText = MagicMock()
    return cv2


def _build_mock_numpy() -> MagicMock:
    np_mod = MagicMock()
    # zeros returns an array-like mock with shape
    arr = MagicMock()
    arr.shape = (480, 640, 4)
    arr.__getitem__ = MagicMock(return_value=arr)
    arr.__setitem__ = MagicMock()
    arr.astype = MagicMock(return_value=arr)
    arr.tobytes = MagicMock(return_value=b"\x00" * (480 * 640 * 3))
    np_mod.zeros = MagicMock(return_value=arr)
    np_mod.uint8 = "uint8"
    np_mod.float32 = "float32"
    np_mod.array = MagicMock(return_value=arr)
    return np_mod


def _make_renderer():
    mock_cv2 = _build_mock_cv2()
    mock_np = _build_mock_numpy()

    fakes = {"cv2": mock_cv2, "numpy": mock_np}
    with patch.dict(sys.modules, fakes):
        mod = load_private_copy("roomkit.video.pipeline.overlay.text", fakes)
        renderer = mod.TextOverlayRenderer()

    return renderer, mock_cv2, mock_np


class TestTextOverlayRenderer:
    def test_overlay_type(self) -> None:
        renderer, _, _ = _make_renderer()
        assert renderer.overlay_type == "text"

    def test_renders_text(self) -> None:
        renderer, cv2, np_mod = _make_renderer()
        canvas = MagicMock()
        canvas.shape = (480, 640, 3)

        overlay = Overlay(id="t1", content="Hello World")
        renderer.render(canvas, overlay, 640, 480)

        # putText should have been called during patch rendering
        cv2.putText.assert_called()

    @pytest.mark.parametrize("content", ["", b"bytes"])
    def test_content_with_no_text_is_skipped(self, content: object) -> None:
        renderer, cv2, _ = _make_renderer()
        canvas = MagicMock()
        canvas.shape = (480, 640, 3)

        overlay = Overlay(id="t1", content=content)
        result = renderer.render(canvas, overlay, 640, 480)
        assert result is canvas
        cv2.putText.assert_not_called()

    def test_cache_invalidation(self) -> None:
        renderer, _, _ = _make_renderer()
        renderer._cache["t1"] = (0, MagicMock(), 100, 30)
        renderer.invalidate_cache("t1")
        assert "t1" not in renderer._cache

    def test_cache_clear_all(self) -> None:
        renderer, _, _ = _make_renderer()
        renderer._cache["a"] = (0, MagicMock(), 100, 30)
        renderer._cache["b"] = (0, MagicMock(), 100, 30)
        renderer.clear_cache()
        assert len(renderer._cache) == 0

    def test_the_style_reaches_opencv_in_its_channel_order(self) -> None:
        renderer, cv2, np_mod = _make_renderer()
        canvas = MagicMock()
        canvas.shape = (480, 640, 3)

        overlay = Overlay(
            id="t1",
            content="Styled",
            style={"font_scale": 1.5, "color": (255, 0, 0)},
        )
        renderer.render(canvas, overlay, 640, 480)

        font_scale, color = cv2.putText.call_args.args[4:6]
        assert font_scale == 1.5
        assert color == (0, 0, 255, 255), "RGB red is BGR (0, 0, 255) to OpenCV"


class TestOverlayPosition:
    def test_all_positions_valid(self) -> None:
        from roomkit.video.pipeline.overlay.base import compute_position

        for pos in OverlayPosition:
            if pos == OverlayPosition.CUSTOM:
                x, y = compute_position(pos, 640, 480, 100, 30, custom_x=50, custom_y=50)
                assert x == 50
                assert y == 50
            else:
                x, y = compute_position(pos, 640, 480, 100, 30)
                assert 0 <= x <= 640
                assert 0 <= y <= 480

    def test_bottom_center(self) -> None:
        from roomkit.video.pipeline.overlay.base import compute_position

        x, y = compute_position(OverlayPosition.BOTTOM_CENTER, 640, 480, 100, 30, padding=10)
        assert x == (640 - 100) // 2
        assert y == 480 - 30 - 10


def test_replacing_an_overlay_refreshes_the_pixels() -> None:
    pytest.importorskip("cv2")
    from roomkit.video.pipeline.filter.base import FilterContext
    from roomkit.video.pipeline.overlay import OverlayFilter, TextOverlayRenderer
    from roomkit.video.video_frame import VideoFrame

    frame = VideoFrame(data=bytes(280 * 100 * 3), codec="raw_rgb24", width=280, height=100)
    stage = OverlayFilter([TextOverlayRenderer()])
    stage.add_overlay(Overlay(id="label", content="Old"))
    first = stage.filter(frame, FilterContext())
    stage.add_overlay(Overlay(id="label", content="Replacement"))
    second = stage.filter(frame, FilterContext())
    assert first.data != second.data
