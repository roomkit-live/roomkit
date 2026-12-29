"""Lazy compatibility paths for the vision tools moved to roomkit-tools."""

from collections.abc import Generator
from contextlib import contextmanager

MODULES = {
    "DescribeScreenTool": "roomkit.video.vision.screen_tool",
    "capture_screen_frame": "roomkit.video.vision.screen_tool",
    "ScreenInputTools": "roomkit.video.vision.screen_input",
    "DescribeWebcamTool": "roomkit.video.vision.webcam_tool",
    "ListWebcamsTool": "roomkit.video.vision.webcam_tool",
    "WebcamInfo": "roomkit.video.vision.webcam_tool",
    "capture_webcam_frame": "roomkit.video.vision.webcam_tool",
    "list_webcams": "roomkit.video.vision.webcam_tool",
    "save_frame": "roomkit.video.vision.webcam_tool",
}
REPLACEMENTS = {name: f"roomkit_tools.roomkit.vision.{name}" for name in MODULES}


@contextmanager
def require_vision_tools() -> Generator[None]:
    """Identify an absent or outdated installation without masking a missing driver."""
    try:
        yield
    except ModuleNotFoundError as exc:
        if exc.name not in {
            "roomkit_tools",
            "roomkit_tools.roomkit",
            "roomkit_tools.roomkit.vision",
        }:
            raise
        raise ImportError(
            "Vision tools require roomkit-tools>=0.9.0. "
            "Run python -m pip install --upgrade 'roomkit-tools>=0.9.0'."
        ) from exc
