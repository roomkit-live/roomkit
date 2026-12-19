"""Offline catalog of OpenAI GPT-Live speech-to-speech models.

Hand-maintained list returned by ``OpenAILiveProvider.available_models``. Kept
apart from ``realtime_models.py`` for the same reason that one is kept apart
from the chat catalog (RFC §25.6): the sets are disjoint. A ``gpt-live-*`` id
opens a Live API session (``/v1/live/sessions``) and nothing else — it answers
no Realtime WebSocket, no chat completion.

Sourced from OpenAI's Live API model docs (developers.openai.com), verified
2026-12-19. No public aggregator mirrors the lineup, so
``scripts/check_models.py`` names this catalog in ``UNMIRRORED_CATALOGS``.

Context windows and pricing are omitted for the reasons the Realtime catalog
gives, with one more: the live model bills *session seconds*, a unit
:class:`~roomkit.providers.ai.base.ModelPricing` does not model, and the
backend it delegates to is billed separately under its own catalog entry.

``supports_vision`` is ``False`` for this WebSocket provider. GPT-Live 1.2
takes live video only over WebRTC.

All three models use the same audio session protocol. The default remains
``gpt-live-1.1``.
"""

from __future__ import annotations

from roomkit.providers.ai.base import ModelInfo

MODELS: list[ModelInfo] = [
    ModelInfo(
        id="gpt-live-1.2",
        display_name="GPT-Live 1.2",
        supports_vision=False,
        capabilities=["full_duplex", "reasoning_delegation"],
    ),
    ModelInfo(
        id="gpt-live-1.1",
        display_name="GPT-Live 1.1",
        supports_vision=False,
        capabilities=["full_duplex", "reasoning_delegation"],
    ),
    ModelInfo(
        id="gpt-live-1",
        display_name="GPT-Live 1",
        supports_vision=False,
        capabilities=["full_duplex", "reasoning_delegation"],
    ),
]
