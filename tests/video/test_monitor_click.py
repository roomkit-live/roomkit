"""Screen coordinates from one capture, with no real desktop access."""

from __future__ import annotations

import json
import sys
from unittest.mock import MagicMock, patch

import pytest

from roomkit.video.vision import DescribeScreenTool, MockVisionProvider, ScreenInputTools


def desktop(left: int, top: int, ratio: int = 1):
    primary = {"left": 0, "top": 0, "width": 1280, "height": 720}
    second = {"left": left, "top": top, "width": 640, "height": 480}
    backend = MagicMock()
    capture = backend.mss.return_value.__enter__.return_value
    capture.monitors = [{}, primary, second]
    width, height = 640 * ratio, 480 * ratio
    capture.grab.return_value = MagicMock(
        width=width, height=height, rgb=bytes(width * height * 3)
    )
    return backend, capture


@pytest.mark.parametrize(
    ("left", "top", "ratio", "expected"),
    [
        (-640, 40, 1, (-630, 60)),
        (200, -480, 1, (210, -460)),
        (1280, 0, 2, (1285, 10)),
    ],
)
async def test_click_uses_the_selected_monitor(left, top, ratio, expected):
    backend, capture = desktop(left, top, ratio)
    mouse = MagicMock()
    vision = MockVisionProvider([json.dumps({"found": True, "cx": 10, "cy": 20})])
    tool = ScreenInputTools(vision=vision, monitor=2)
    with (
        patch.dict(sys.modules, {"mss": backend, "pyautogui": mouse}),
        patch.dict("os.environ", {"GDK_SCALE": "1"}),
    ):
        await tool.handler("click_element", {"element": "Save"})
    capture.grab.assert_called_once_with(capture.monitors[2])
    backend.mss.assert_called_once()
    mouse.click.assert_called_once_with(*expected, clicks=1, button="left")


@pytest.mark.parametrize(("monitor", "x"), [(2, 640), (3, 12), (-1, 12)])
async def test_never_clicks_outside_the_captured_monitor(monitor, x):
    backend, _ = desktop(1280, 0)
    mouse = MagicMock()
    vision = MockVisionProvider([json.dumps({"found": True, "cx": x, "cy": 12})])
    tool = ScreenInputTools(vision=vision, monitor=monitor)
    with patch.dict(sys.modules, {"mss": backend, "pyautogui": mouse}):
        answer = await tool.handler("click_element", {"element": "Save"})
    assert "Could not find" in answer
    mouse.click.assert_not_called()


async def test_chat_gets_only_text_from_the_screen():
    backend, capture = desktop(1280, 0)
    vision = MockVisionProvider(["Two buttons"])
    with patch.dict(sys.modules, {"mss": backend}):
        answer = await DescribeScreenTool(vision, monitor=2).handler(
            "describe_screen", {"query": "How many buttons?"}
        )
    capture.grab.assert_called_once_with(capture.monitors[2])
    assert answer == "Two buttons"


@pytest.mark.parametrize(
    "answer",
    [
        "[]",
        'partial "found": true, "cx": 10.9, "cy": 12',
        'partial "found": trueish, "cx": 10, "cy": 12',
        'partial "found": false, "cx": 10, "found": true, "cy": 12',
        'partial "found": true, "cx": 10, "cy": 12, "cx": 3',
        '{"found": "false", "cx": 10, "cy": 15}',
        '{"found": true, "cx": -0.5, "cy": 12}',
        '{"found": true, "cy": 12}',
        '{"found": true, "cx": true, "cy": 30}',
        '{"found": true, "cx": 20, "cy": 30, "box": {"x1": -40, "x2": 80, "y1": 1, "y2": 11}}',
    ],
)
async def test_malformed_location_never_clicks(answer):
    backend, _ = desktop(1280, 0)
    mouse = MagicMock()
    tool = ScreenInputTools(vision=MockVisionProvider([answer]), monitor=2)
    with patch.dict(sys.modules, {"mss": backend, "pyautogui": mouse}):
        result = await tool.handler("click_element", {"element": "Save"})
    assert "Could not find" in result
    mouse.click.assert_not_called()
