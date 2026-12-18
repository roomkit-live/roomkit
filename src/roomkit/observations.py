"""Ephemeral model inputs sampled between tool rounds (RFC §6.4)."""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from roomkit.channels._mark_copies import without_mark_copies
from roomkit.providers.ai.base import AIImagePart, AIMessage, AITextPart

__all__ = ["ModelObservation", "ObservationPolicy", "ObservationRequest"]

logger = logging.getLogger("roomkit.observations")


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelObservation:
    """One view. Only the description and image are shown to the model."""

    sequence: int
    description: str = field(default="", repr=False)
    image: AIImagePart | None = field(default=None, repr=False)
    source: str = ""
    timestamp_ms: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.sequence < 0 or not (self.description or self.image):
            raise ValueError("Expected an unsigned sequence and text or an image")


@dataclass(frozen=True, slots=True)
class ObservationRequest:
    """Scope, last accepted sequence and served local calls in the preceding round."""

    room_id: str | None
    channel_id: str
    previous_sequence: int | None
    served_tools: tuple[str, ...]
    needs_fresh: bool


@dataclass(frozen=True, slots=True)
class ObservationPolicy:
    """Await one view per generation. The host scopes its source by room and channel."""

    observe: Callable[[ObservationRequest], Awaitable[ModelObservation | None]]
    invalidate_after: frozenset[str] = frozenset()
    timeout_seconds: float = 2.0

    def __post_init__(self) -> None:
        if isinstance(self.invalidate_after, str):
            raise TypeError("invalidate_after must be a collection of tool names")
        object.__setattr__(self, "invalidate_after", frozenset(self.invalidate_after))
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("Expected a finite, positive observation timeout")


@dataclass(slots=True)
class _ObservationCursor:
    """One turn's watermark. Never retain pixels or model messages here."""

    sequence: int | None = None
    served: tuple[str, ...] = ()
    invalid: bool = False

    async def sample(
        self, policy: ObservationPolicy, room_id: str | None, channel_id: str
    ) -> AIMessage | None:
        if self.sequence is not None and not policy.invalidate_after.isdisjoint(self.served):
            self.invalid = True
        request = ObservationRequest(room_id, channel_id, self.sequence, self.served, self.invalid)
        self.served = ()
        try:
            async with asyncio.timeout(policy.timeout_seconds):
                view = await policy.observe(request)
        except TimeoutError:
            return None
        except Exception:
            # The host's source failed: no sample, and the turn goes on.
            logger.warning("Observation failed for channel %s", channel_id, exc_info=True)
            return None
        if view is None:
            return None
        if self.sequence is not None and (
            view.sequence < self.sequence or (self.invalid and view.sequence == self.sequence)
        ):
            return None
        self.sequence = view.sequence
        self.invalid = False
        return _shown(view)


def _shown(view: ModelObservation) -> AIMessage:
    """The view as the model reads it: observed data, whose text may quote
    anything, a copy of a runtime mark included (RFC §6.4)."""
    text = without_mark_copies(view.description)
    if view.image is None:
        return AIMessage(role="user", content=text)
    if not text:
        return AIMessage(role="user", content=[view.image])
    return AIMessage(role="user", content=[AITextPart(text=text), view.image])
