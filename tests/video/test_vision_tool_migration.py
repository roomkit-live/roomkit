"""The SDK keeps lazy, deprecated aliases for the Python vision tools."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

_TOOLS = {
    "screen_tool": ("DescribeScreenTool", "capture_screen_frame"),
    "screen_input": ("ScreenInputTools",),
    "webcam_tool": (
        "DescribeWebcamTool",
        "ListWebcamsTool",
        "WebcamInfo",
        "capture_webcam_frame",
        "list_webcams",
        "save_frame",
    ),
}


@pytest.mark.parametrize(
    ("module", "name"),
    [
        (module, name)
        for leaf, names in _TOOLS.items()
        for module in ("roomkit.video", "roomkit.video.vision", f"roomkit.video.vision.{leaf}")
        for name in names
    ],
)
def test_alias_warns_and_returns_the_tool(module: str, name: str) -> None:
    from roomkit_tools.roomkit import vision

    with pytest.warns(FutureWarning) as caught:
        tool = getattr(importlib.import_module(module), name)
    assert tool is getattr(vision, name)
    assert len(caught) == 1
    assert f"from roomkit_tools.roomkit.vision import {name}" in str(caught[0].message)
    assert Path(caught[0].filename) == Path(__file__)


def test_from_import_warns_once() -> None:
    with pytest.warns(FutureWarning, match="will be removed") as caught:
        from roomkit.video import DescribeScreenTool
    from roomkit_tools.roomkit.vision import DescribeScreenTool as Replacement

    assert len(caught) == 1
    assert DescribeScreenTool is Replacement


@pytest.mark.parametrize("missing", ["roomkit_tools", "roomkit_tools.roomkit.vision"])
def test_video_does_not_need_the_optional_tools(missing: str) -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from roomkit.video import MockVisionProvider, VisionProvider
from roomkit.video.vision import VisionResult

assert issubclass(MockVisionProvider, VisionProvider)
assert "roomkit_tools" not in sys.modules
sys.modules[sys.argv[1]] = None
try:
    from roomkit.video.vision import DescribeWebcamTool
except ImportError as exc:
    assert "roomkit-tools>=0.9.0" in str(exc), str(exc)
else:
    raise AssertionError("Tool resolved without roomkit-tools")
""",
            missing,
        ],
        check=True,
    )
