"""Reusable ``describe_screen`` tool for AI voice/chat agents.

Captures a full-resolution screenshot and analyzes it with a
:class:`VisionProvider`, returning a natural-language description.

Example with RealtimeVoiceChannel::

    from roomkit.video.vision import DescribeScreenTool
    from roomkit_providers.vision.gemini import GeminiVision, GeminiVisionConfig

    vision = GeminiVision(GeminiVisionConfig(api_key="..."))
    screen_tool = DescribeScreenTool(vision)

    voice = RealtimeVoiceChannel(
        "voice",
        provider=provider,
        transport=backend,
        tools=[screen_tool.definition],
        tool_handler=screen_tool.handler,
    )
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from roomkit.core.exceptions import UnservedToolCallError
from roomkit.telemetry.redaction import log_content
from roomkit.video.video_frame import VideoFrame
from roomkit.video.vision.base import VisionProvider

logger = logging.getLogger("roomkit.video.vision.screen_tool")

TOOL_NAME = "describe_screen"

TOOL_DEFINITION: dict[str, Any] = {
    "name": TOOL_NAME,
    "description": (
        "Look at the user's screen right now and answer a specific visual question. "
        "You MUST call this tool whenever the user asks about anything visible on "
        "their screen. NEVER guess — always look first. "
        "Ask a precise, detailed question for accurate results."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "A precise visual question about the screen. "
                    "Examples: 'List all icons in the taskbar', "
                    "'What URL is in the address bar?', "
                    "'What text is visible in the main area?'"
                ),
            },
        },
        "required": ["query"],
    },
}


def capture_screen_frame(monitor: int = 1) -> VideoFrame | None:
    """Capture a full-resolution screenshot as a raw RGB :class:`VideoFrame`.

    Uses ``mss`` for cross-platform screen capture.  Unlike
    :class:`ScreenCaptureBackend` frames (which may be downscaled), this
    always returns native resolution for accurate text reading.

    Args:
        monitor: Monitor index (1 = primary, 2+ = secondary).

    Returns:
        A ``VideoFrame`` with ``codec="raw_rgb24"``, or ``None`` on failure.
    """
    capture = _capture(monitor)
    return capture.frame if capture else None


@dataclass(frozen=True)
class _Capture:
    """Pair pixels with the desktop rectangle used for this exact capture."""

    frame: VideoFrame
    left: int
    top: int
    width: int
    height: int

    def position(self, x: int, y: int, scale: tuple[float, float]) -> tuple[int, int]:
        # A Retina screenshot can have more pixels than the monitor has points.
        # Add the monitor origin in desktop units, including negative offsets.
        return (
            int((self.left + x * self.width // self.frame.width) * scale[0]),
            int((self.top + y * self.height // self.frame.height) * scale[1]),
        )


def _capture(monitor: int) -> _Capture | None:
    try:
        import mss
    except ImportError:
        logger.error("mss is required — pip install roomkit[screen-capture]")
        return None

    try:
        with mss.mss() as desktop:
            monitors = desktop.monitors
            if monitor < 0 or monitor >= len(monitors):
                logger.error("Monitor %d not found (available: %d)", monitor, len(monitors) - 1)
                return None
            rect = monitors[monitor]
            shot = desktop.grab(rect)
            frame = VideoFrame(
                data=shot.rgb, codec="raw_rgb24", width=shot.width, height=shot.height
            )
            return _Capture(frame, rect["left"], rect["top"], rect["width"], rect["height"])
    except Exception:
        logger.exception("Failed to capture screenshot")
        return None


class DescribeScreenTool:
    """Screen vision tool for AI agents.

    Captures a fresh full-resolution screenshot and analyzes it with
    a :class:`VisionProvider`, passing the query as a per-call prompt.

    Args:
        vision: Vision provider for frame analysis.
        monitor: Monitor index to capture (1 = primary).

    Example::

        vision = GeminiVision(GeminiVisionConfig(api_key="..."))
        tool = DescribeScreenTool(vision, monitor=1)

        channel = RealtimeVoiceChannel(
            "voice",
            tools=[tool.definition],
            tool_handler=tool.handler,
        )
    """

    def __init__(self, vision: VisionProvider, *, monitor: int = 1) -> None:
        self._vision = vision
        self._monitor = monitor

    @property
    def definition(self) -> dict[str, Any]:
        """Tool definition dict for ``RealtimeVoiceChannel(tools=[...])``."""
        return TOOL_DEFINITION

    async def analyze(self, query: str) -> str:
        """Capture a fresh screenshot and analyze it with *query*."""
        frame = capture_screen_frame(self._monitor)
        if frame is None:
            return "No screen frame available. Please wait a moment."

        result = await self._vision.analyze_frame(frame, prompt=query)
        return result.description or "Could not analyze the screen."

    async def handler(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> str:
        """Tool handler for describe_screen."""
        if name != TOOL_NAME:
            raise UnservedToolCallError(f"tool {name!r} is not served here")

        query = str(arguments.get("query", "Describe what is on this screen."))
        log_content(logger, logging.INFO, "describe_screen", content=query)
        result = await self.analyze(query)
        log_content(logger, logging.INFO, "describe_screen result", content=result)
        return result
