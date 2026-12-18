"""Object boxes as detectors give them, brought to whole pixels."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("roomkit.video.pipeline.filter")

_FARTHEST_PIXEL = 0xFFFFFFFF


@dataclass(frozen=True, slots=True)
class SeenObjects:
    """What a detector saw on a frame."""

    placed: list[dict[str, Any]] = field(default_factory=list)
    """The detections whose box is one, in whole pixels."""
    labels: frozenset[str] = frozenset()
    """Every label, those without a usable box included: a filter that hides a
    frame by its labels must hide it all the same."""

    def beside(self, other: SeenObjects) -> SeenObjects:
        """These objects and those another detector saw on the same frame."""
        return SeenObjects([*self.placed, *other.placed], self.labels | other.labels)


def seen_objects(
    detections: Iterable[dict[str, Any]], size: tuple[int, int] | None = None
) -> SeenObjects:
    """*detections*, their boxes in whole pixels inside *size* (width, height).

    Without a size only the left and top edges are known. A detection whose box
    is no box is logged and keeps its label alone.
    """
    placed: list[dict[str, Any]] = []
    labels: set[str] = set()
    for item in detections:
        label = item.get("label")
        if isinstance(label, str) and label.strip():
            labels.add(label)
        try:
            placed.append({**item, "box": _pixel_box(item.get("box"), size)})
        except (TypeError, ValueError):
            logger.warning(
                "Detection %r keeps its label only: its box %r is not [left, top, right, bottom]",
                label,
                item.get("box"),
            )
    return SeenObjects(placed, frozenset(labels))


def _pixel_box(box: Any, size: tuple[int, int] | None) -> tuple[int, int, int, int]:
    left, top, right, bottom = (float(corner) for corner in box)
    if not all(map(math.isfinite, (left, top, right, bottom))) or left > right or top > bottom:
        raise ValueError("Expected an ordered box")
    width, height = size or (_FARTHEST_PIXEL, _FARTHEST_PIXEL)
    return _clip(left, width), _clip(top, height), _clip(right, width), _clip(bottom, height)


def _clip(corner: float, edge: int) -> int:
    return int(min(max(corner, 0), edge))
