"""Legacy model list from ``roomkit_providers.llm.polargrid.PolarGrid``."""

from __future__ import annotations

from typing import cast

from pydantic import BaseModel

from roomkit.providers._catalogue import expose_models as _expose_models
from roomkit.providers._catalogue import provider_module
from roomkit.providers.ai.base import ModelInfo

MODELS: list[ModelInfo]


class PolarGridRegion(BaseModel):
    """A PolarGrid edge.

    Returned both by the curated catalog (:func:`available_regions`) and
    by the live :meth:`~roomkit.providers.polargrid.PolarGridAIProvider.connected_region`.
    PolarGrid exposes no live list of all regions over the edge API, so the
    connected-edge query reports only the routed edge.

    Attributes:
        id: Edge id (e.g. ``"yul-02"``, ``"yvr-02"``).
        name: Human-readable edge name (e.g. ``"Montreal 02"``).
        location: Geographic placement (e.g. ``"Canada East"``, ``"US West"``)
            — Canadian edges (``location`` starts with ``"Canada"``) are the
            ones that keep data on Canadian soil.
    """

    id: str | None = None
    name: str | None = None
    location: str | None = None


MAX_TOKENS = 4096
REGIONS: list[PolarGridRegion]
REGION_ALIASES: dict[str, str]
PILOT_MODELS: list[ModelInfo]
VOICE_MODELS: list[ModelInfo]
MODELS_BY_ID: dict[str, ModelInfo]
CURATED_BY_ID: dict[str, ModelInfo]
_DETAILS = "roomkit_providers._shared.polargrid"


def resolve_region_id(region: str) -> str | None:
    """Resolve aliases against the same edges as the native client."""
    return cast(str | None, provider_module(_DETAILS).resolve_region_id(region))


def region_choices() -> str:
    """Return the supported locations for a configuration error."""
    return str(provider_module(_DETAILS).region_choices())


def __getattr__(name: str) -> object:
    if name == "REGIONS":
        edges = provider_module("roomkit_providers.llm.polargrid").PolarGrid.available_regions()
        return [PolarGridRegion.model_validate(edge.model_dump()) for edge in edges]
    if name in {"REGION_ALIASES", "PILOT_MODELS", "VOICE_MODELS", "MODELS_BY_ID", "CURATED_BY_ID"}:
        return getattr(provider_module(_DETAILS), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_expose_models(globals(), "roomkit_providers.llm.polargrid.PolarGrid")
