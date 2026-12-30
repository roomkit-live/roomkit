"""PolarGrid chat through roomkit-providers."""

from __future__ import annotations

from typing import Protocol, cast

from pydantic import BaseModel

from roomkit.providers._native_chat import NativeChatProvider
from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.ai.chat_request import ChatDialect
from roomkit.providers.polargrid import models as _catalogue
from roomkit.providers.polargrid.config import PolarGridConfig
from roomkit.providers.polargrid.models import PolarGridRegion

# Offline rendering for callers of chat_messages.
POLARGRID_CHAT = ChatDialect(names_tool_results=True, flattens_text=True)
"""PolarGrid's rendering: text sent flat (blocks only for an image), no empty
message, each tool message naming its tool."""


class _RegionalChat(Protocol):
    async def connected_region(self) -> BaseModel: ...


class PolarGridAIProvider(NativeChatProvider):
    """Use the native PolarGrid chat client with the SDK configuration."""

    def __init__(self, config: PolarGridConfig) -> None:
        super().__init__(config, PolarGridConfig, "polargrid", "PolarGrid")

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Curated, offline snapshot of the chat models on PolarGrid's public edges.

        A customer-pilot model (``qwen-3.6-35b-a3b``) is recognised but not
        advertised: see :data:`~roomkit.providers.polargrid.models.PILOT_MODELS`.
        See :meth:`list_models` for the live, edge-specific set (which also
        includes the STT/TTS models).
        """
        return _catalogue.MODELS

    @classmethod
    def _curated_index(cls) -> dict[str, ModelInfo]:
        # Public and pilot models alike: a pilot edge lists qwen-3.6-35b-a3b,
        # and its display name and vision flag should backfill there too; the
        # speech models an edge lists, their display names.
        return _catalogue.CURATED_BY_ID

    @classmethod
    def available_regions(cls) -> list[PolarGridRegion]:
        """Curated, offline catalog of PolarGrid edges (id, name, location).

        PolarGrid serves no live full-region list over the edge API, so this
        is the authoritative static set. Canadian edges have ``location``
        starting with ``"Canada"`` (data residency / Law 25).
        """
        return _catalogue.REGIONS

    async def connected_region(self) -> PolarGridRegion:
        """Return the edge selected by the same client that handles chat."""
        edge = await cast(_RegionalChat, self._client).connected_region()
        return PolarGridRegion.model_validate(edge.model_dump())
