"""Object boxes as detectors give them, brought to whole pixels."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from typing import Any

logger = logging.getLogger("roomkit.video.pipeline.filter")

_FARTHEST_PIXEL = 0xFFFFFFFF


def with_pixel_boxes(
    detections: Iterable[dict[str, Any]], size: tuple[int, int] | None = None
) -> list[dict[str, Any]]:
    """*detections* with boxes in whole pixels, inside *size* (width, height).

    Without a size only the left and top edges are known. A detection whose box
    is no box is logged and left out: the others of its frame still count.
    """
    usable: list[dict[str, Any]] = []
    for item in detections:
        try:
            usable.append({**item, "box": _pixel_box(item.get("box"), size)})
        except (TypeError, ValueError):
            logger.warning(
                "Detection %r left out: its box %r is not [left, top, right, bottom]",
                item.get("label"),
                item.get("box"),
            )
    return usable


def _pixel_box(box: Any, size: tuple[int, int] | None) -> tuple[int, int, int, int]:
    left, top, right, bottom = (float(corner) for corner in box)
    if not all(map(math.isfinite, (left, top, right, bottom))) or left > right or top > bottom:
        raise ValueError("Expected an ordered box")
    width, height = size or (_FARTHEST_PIXEL, _FARTHEST_PIXEL)
    return _clip(left, width), _clip(top, height), _clip(right, width), _clip(bottom, height)


def _clip(corner: float, edge: int) -> int:
    return int(min(max(corner, 0), edge))
