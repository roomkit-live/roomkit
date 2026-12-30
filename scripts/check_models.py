#!/usr/bin/env python3
"""Check the offline model catalogs against a live upstream source.

The chat and image catalogs in ``roomkit_providers``
exist so a provider can answer offline — a context window, an image model's
rates. That makes them useful and stale-able at the same time: nothing in a
test suite notices when a vendor ships a new flagship or changes a window,
because the catalog is self-consistent either way. This script is what notices,
so a release does not quietly ship last quarter's lineup.

Local model archives on GitHub can change under the same URL. Compare their
pinned SHA-256 values with the release assets before shipping. Run with
``--local-only`` to check just these downloads.

The reference is OpenRouter's ``/api/v1/models``, which is public, needs no key,
and republishes ids, context windows, modalities, and rates for every major
vendor — one request covers Anthropic, OpenAI, Google, Mistral, and xAI. The
Image-API-only lineups it does not route there are checked against its equally
public ``/api/v1/images/models`` instead (see ``Catalog.source``). Either way
it is a mirror, not the vendor, so treat a finding as "go read the vendor's
docs", never as a value to paste in blind.

A catalog is compared against the upstream slice matching its output modality
(:func:`belongs_to`), so the chat and image lineups a vendor publishes under one
namespace never contaminate each other.

What has no mirror is named rather than skipped: Ollama (a local pull registry)
and PolarGrid (private edges) carry their own verification dates, and
``UNMIRRORED_CATALOGS`` lists the rest with the reason each was not found. A
catalog nobody checks is the one that goes stale, so silence about it would read
as coverage.

Reported:

  DRIFT    a catalog id whose context window disagrees with upstream — an
           actively wrong number, the one failure that silently mistrims
           conversation history.
  PRICE    a rate the catalog states and upstream quotes differently — the
           failure that bills the wrong amount. A non-zero upstream rate that
           the catalog leaves unset is also reported, unless the units are
           explicitly known to be incomparable.
  MISSING  an upstream model newer than everything the catalog knows in that
           same family — i.e. the vendor moved on.
  GONE     a non-deprecated catalog id upstream no longer lists — a candidate
           retirement, reported as a warning because a mirror lagging is at
           least as likely as a real removal.

Whether every model *has* a price is not checked here: that one needs neither
network nor release, so it lives in the test suite
(``tests/test_providers/test_ai_models.py``) and fails on the commit that adds
an unpriced model.

Exit codes: 0 clean, 1 findings, 2 upstream unreachable (network, not drift —
callers should warn and continue rather than block on someone else's outage).
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import logging
import math
import re
import sys
import urllib.request
from dataclasses import dataclass, field
from importlib import import_module
from typing import Any

from roomkit_providers.local_models import ModelFile, list_local_models

from roomkit.providers.ai.base import ModelInfo

logger = logging.getLogger("roomkit.check_models")
UPSTREAM_URL = "https://openrouter.ai/api/v1/models"
IMAGES_UPSTREAM_URL = "https://openrouter.ai/api/v1/images/models"
_GITHUB_RELEASE = re.compile(
    r"https://github\.com/([\w.-]+/[\w.-]+)/releases/download/([^/]+)/[^/]+"
)
_FETCH_ERRORS = (OSError, http.client.HTTPException, ValueError)


@dataclass(frozen=True)
class Catalog:
    """One curated catalog and the upstream slice it is compared against.

    Attributes:
        label: Name used in findings.
        module: Fully qualified provider class exposing ``available_models()``.
        prefix: Upstream vendor namespace this catalog's ids live under.
        prefixed: Whether the catalog's own ids already carry that namespace
            (OpenRouter's do), so nothing is stripped.
        track_new: Whether to report upstream models newer than everything the
            catalog knows in the same family.
        modality: Upstream output modality this catalog covers. Keeps the
            text and image slices from contaminating each other — a vendor
            publishes both under one namespace, and comparing a catalog
            against the wrong half reports every id as retired.
        source: Which upstream listing to compare against. ``"models"`` is
            ``/api/v1/models`` — chat-completions routing, with context
            windows and per-token rates. ``"images"`` is
            ``/api/v1/images/models`` — the Image API's own listing, which is
            the only mirror that carries the per-image-billed lineups (xAI's
            Grok Imagine, Seedream, FLUX…). It republishes ids and creation
            dates but no windows and no inline rates, so an image-sourced
            catalog is checked for existence and retirement, not price.
    """

    label: str
    module: str
    prefix: str
    prefixed: bool = False
    track_new: bool = True
    modality: str = "text"
    source: str = "models"


CATALOGS: list[Catalog] = [
    Catalog("anthropic", "roomkit_providers.llm.anthropic.Anthropic", "anthropic/"),
    Catalog("openai", "roomkit_providers.llm.openai.OpenAI", "openai/"),
    Catalog("gemini", "roomkit_providers.llm.gemini.Gemini", "google/"),
    Catalog("mistral", "roomkit_providers.llm.mistral.Mistral", "mistralai/"),
    Catalog("xai", "roomkit_providers.llm.xai.XAI", "x-ai/"),
    Catalog("meta", "roomkit_providers.llm.meta.Meta", "meta/"),
    # Both namespaces upstream are dominated by open-weight checkpoints and
    # legacy lines the vendors' own hosted APIs no longer answer to — 13
    # deepseek ids for a two-model lineup, 47 qwen ids for five hosted ones — so
    # "something newer exists in this family" is always true and would be noise
    # rather than signal. Retirements and price drift still report.
    Catalog("deepseek", "roomkit_providers.llm.deepseek.DeepSeek", "deepseek/", track_new=False),
    Catalog("qwen", "roomkit_providers.llm.qwen.Qwen", "qwen/", track_new=False),
    # An intentionally partial slice of 300+ aggregated models, so "something
    # newer exists" is always true and would be noise rather than signal.
    Catalog(
        "openrouter",
        "roomkit_providers.llm.openrouter.OpenRouter",
        "",
        prefixed=True,
        track_new=False,
    ),
    Catalog(
        "gemini-image", "roomkit_providers.image.gemini.GeminiImage", "google/", modality="image"
    ),
    # Ids only: the per-token rates in this catalog come from OpenAI's own
    # pricing page, which the images listing does not quote.
    Catalog(
        "openai-image",
        "roomkit_providers.image.openai.OpenAIImage",
        "openai/",
        modality="image",
        source="images",
    ),
    Catalog(
        "xai-image",
        "roomkit_providers.image.xai.XAIImage",
        "x-ai/",
        modality="image",
        source="images",
    ),
    Catalog(
        "meta-image",
        "roomkit_providers.image.meta.MetaImage",
        "meta/",
        modality="image",
        source="images",
    ),
    # An intentionally partial slice of 40+ aggregated image models, so
    # "something newer exists" is always true and would be noise.
    Catalog(
        "openrouter-image",
        "roomkit_providers.image.openrouter.OpenRouterImage",
        "",
        prefixed=True,
        track_new=False,
        modality="image",
        source="images",
    ),
]

# Catalogs with no upstream to compare against, and why. Printed on every run:
# a catalog nobody checks is the one that goes stale, and silence about it
# reads as coverage. Each entry is a claim that someone looked for a mirror.
UNMIRRORED_CATALOGS: dict[str, str] = {
    "cerebras": (
        "OpenRouter's vendor namespaces do not identify Cerebras's hosted ids, "
        "tier limits or rates. Verify against https://api.cerebras.ai/public/v1/models "
        "and Cerebras model cards (checked 2026-09-09); Qwen's public zero prices "
        "disagree with its card, so the catalog uses the card's Developer rates."
    ),
    "kimi": (
        "the mirror's moonshotai/ rows quote routed hosts, at rates and cache prices "
        "that are not Kimi's own, and list no -highspeed id. Verify against "
        "https://platform.kimi.ai/docs/pricing/chat (checked 2026-11-04)."
    ),
    "minimax": (
        "the mirror's minimax/ rows use other ids (minimax-m3, not MiniMax-M3) and quote "
        "routed hosts, half MiniMax's rate on M3.1-Flash. Verify against "
        "https://platform.minimax.io/docs/guides/pricing-paygo (checked 2026-11-04)."
    ),
    "openai-realtime": (
        "the mirror routes chat completions; the gpt-realtime-* lineup lives on the "
        "Realtime WebSocket API and is absent from it — its gpt-audio/gpt-audio-mini "
        "are the chat-completions audio models, not these (checked 2026-08-07). Ids "
        "come from OpenAI's Realtime API docs."
    ),
    "openai-live": (
        "the gpt-live-* lineup lives on the Live API (/v1/live/sessions), which no "
        "aggregator mirrors; the live model bills session seconds, a unit the mirror's "
        "token rates cannot express (checked 2026-12-19). Ids come from OpenAI's Live "
        "API docs."
    ),
    "gemini-realtime": (
        "no public aggregator mirrors the Live API lineup (checked 2026-08-07). Ids "
        "come from Google's Live API docs and are the ones this repo's examples run."
    ),
    "xai-realtime": (
        "the mirror lists xAI's chat models only; grok-2-audio is a Realtime "
        "WebSocket id absent from it (checked 2026-08-07). Sourced from the xAI "
        "audio capability docs."
    ),
}

# Upstream slugs that are routing lanes rather than distinct vendor models.
# Flagging them as "missing from the catalog" would ask for ids the vendor's
# own API rejects.
_ROUTING_SUFFIXES = ("-fast",)

# Upstream slugs the mirror invents or resolves differently, so their absence
# from a catalog is correct. Case-by-case, because the same suffix can be real
# on one tier and not another: `gpt-5.5-pro` and `gpt-5.4-pro` are genuine
# OpenAI ids, while the 5.6 tier ships no `-pro` id at all.
MIRROR_ONLY: dict[str, str] = {
    "openai/gpt-6-astra-pro": (
        "mirror route, not an official model id: Astra's model page lists gpt-6-astra "
        "and the model guide points to reasoning.mode=pro (official docs, 2026-09-08)"
    ),
    "openai/gpt-6-sol-pro": (
        "mirror route, not an official model id: 404 on OpenAI's model pages, absent "
        "from its model list and pricing page (official docs, 2026-09-22)"
    ),
    "openai/gpt-6.1-sol-pro": (
        "mirror route, not an official model id: 404 on OpenAI's model page, absent "
        "from its pricing page, and gpt-6.1-sol's page names no pro variant "
        "(official docs, 2026-09-30)"
    ),
    "openai/gpt-6-luna-pro": (
        "mirror route, not an official model id: 404 on OpenAI's model pages, absent "
        "from its model list and pricing page (official docs, 2026-09-22)"
    ),
    "openai/gpt-6.2-astra-pro": (
        "mirror route, not an official model id: 404 on OpenAI's model page, absent "
        "from its model list and pricing page, and gpt-6.2-astra's page names no pro "
        "variant (official docs, 2026-11-18)"
    ),
    "openai/gpt-6.2-sol-pro": (
        "mirror route, not an official model id: 404 on OpenAI's model page, absent "
        "from its model list and pricing page, and gpt-6.2-sol's page names no pro "
        "variant (official docs, 2026-11-18)"
    ),
    "openai/gpt-5.6-sol-pro": "no -pro id in OpenAI's 5.6 tier (pricing page, 2026-08-05)",
    # The images mirror sells OpenAI's lineup under product slugs of its own;
    # none of these is an id the OpenAI API answers to (SDK 2.54.0 ImageModel
    # literal, checked 2026-08-21).
    "openai/gpt-5-image": "mirror-side slug; not an OpenAI API image model id",
    "openai/gpt-5-image-mini": "mirror-side slug; not an OpenAI API image model id",
    "openai/gpt-5.4-image-2": "mirror-side slug; not an OpenAI API image model id",
    "openai/gpt-5.6-terra-pro": "no -pro id in OpenAI's 5.6 tier (pricing page, 2026-08-05)",
    "openai/gpt-5.6-luna-pro": "no -pro id in OpenAI's 5.6 tier (pricing page, 2026-08-05)",
    "openai/gpt-6.1-terra-pro": (
        "no -pro id in OpenAI's 6.1 tier (pricing page; its model page answers 404, 2026-10-27)"
    ),
    # The images mirror routes Muse Image under a product slug; the Meta Model
    # API answers only to muse-image-1.0 (GET /v1/models, 2026-09-27).
    "meta/muse-image": "mirror-side slug; Meta's API id is muse-image-1.0",
    # Same for Muse Wonder: the Meta Model API answers only to muse-wonder-1.0
    # (GET /v1/models and dev.meta.ai/docs/models, 2026-10-12).
    "meta/muse-wonder": "mirror-side slug; Meta's API id is muse-wonder-1.0",
    # Ember's model page names muse-ember-1.0 (dev.meta.ai/docs/muse-ember,
    # 2026-11-09); the mirror uses the product slug.
    "meta/muse-ember": "mirror-side slug; Meta's API id is muse-ember-1.0",
    # Open weights (Apache 2.0) that the mirror hosts; the Meta Model API does
    # not serve them (GET /v1/models, 2026-09-27). roomkit reaches Glimmer
    # through a self-hosted server: vLLM, llama.cpp, Ollama.
    "meta/muse-glimmer-30b": "open-weight model the Meta Model API does not serve",
    # dev.meta.ai/docs/models gives Glimmer no API endpoint, self-host only
    # (2026-12-19).
    "meta/muse-glimmer-1.5": "open-weight model the Meta Model API does not serve",
    # Same for Muse Spark Open, which the mirror describes as a coding-optimized
    # open-weight model: GET /v1/models on the Meta Model API lists no such id
    # (2026-10-16).
    "meta/muse-spark-open": "open-weight model the Meta Model API does not serve",
}

# Catalog ids where roomkit's value is deliberately not the mirror's. Each one
# is a decision, so it carries its reason — an entry here is a claim that
# someone checked the vendor, not that the finding was inconvenient.
DELIBERATE: dict[str, str] = {
    # The mirror advertises the ceiling reachable with Anthropic's 1M-context
    # beta header. roomkit sends no beta headers of its own, so the window a
    # caller actually gets is the default 200K.
    "claude-sonnet-4-5": "200K is the no-beta default; mirror reports the 1M beta ceiling",
    "claude-sonnet-4-5-20250929": "200K is the no-beta default; mirror reports the beta ceiling",
    # OpenRouter currently mirrors the Sol/Terra ceiling onto the whole 5.6
    # family. OpenAI's migration guide gives Luna its smaller live limit.
    "gpt-5.6-luna": "OpenAI documents 400K; mirror reports the 1.05M Sol/Terra ceiling",
    # Project Glasswing only — never published on a public aggregator.
    "claude-mythos-5": "Project Glasswing access only, absent from public mirrors",
    "claude-mythos-5-1": "Project Glasswing access only, absent from public mirrors",
    # xAI hosts it, but OpenRouter's Image API routes only the 2.0 and quality
    # ids, so absence from the mirror says nothing (docs.x.ai models page,
    # 2026-08-21).
    "grok-imagine-image": "hosted by xAI; the images mirror routes only its siblings",
    # xAI's dated variant ids; the mirror republishes only the undated forms.
    "grok-4.20-0309-reasoning": "mirror carries the undated grok-4.20 alias instead",
    "grok-4.20-0309-non-reasoning": "mirror carries the undated grok-4.20 alias instead",
    "grok-4.20-multi-agent-0309": "mirror carries the undated alias instead",
    # Alibaba's hosted VL model. The mirror republishes the open-weight
    # qwen3-vl-* checkpoints (235b, 30b, 32b, 8b) that anyone can self-host,
    # not the `-plus` id Model Studio answers to (billing page, 2026-08-14).
    "qwen3-vl-plus": "hosted-only id; mirror carries the open-weight qwen3-vl checkpoints",
    # Mistral Large 3 (v25.12): the mirror dropped the dated id, but Mistral's
    # model page still documents it with no deprecation, and its deprecation
    # table names it as the replacement for mistral-large-2407 (2026-09-22).
    "mistral-large-2512": "still documented and not deprecated on docs.mistral.ai",
    # Mistral Large 4's undated alias; Mistral's /v1/models lists it beside
    # mistral-large-4-0 (2026-10-09), the mirror carries the dated id only.
    "mistral-large-4": "alias of mistral-large-4-0 on Mistral's API; mirror lists the dated id",
    # Meta's own id; the images mirror routes the same model as meta/muse-image
    # (Meta Model API GET /v1/models, 2026-09-27).
    "muse-image-1.0": "Meta's API id; the images mirror routes it as muse-image",
    # Its rates ($4 / $20 / $0.20 cached per million) read on Meta's pricing
    # page (2026-10-12) match the mirror's meta/muse-wonder.
    "muse-wonder-1.0": "Meta's API id; the mirror routes it as meta/muse-wonder",
    # Window and rates verified against Meta's model and pricing pages,
    # 2026-11-09, including the 3x tier above 200K input tokens.
    "muse-ember-1.0": "Meta's API id; the mirror routes it as meta/muse-ember",
}

# Catalog ids whose *rates* deliberately differ from the mirror's, same rule as
# DELIBERATE: an entry is a claim that someone read the vendor's own price list.
PRICE_DELIBERATE: dict[str, str] = {
    # The mirror resells these two at exactly OpenAI's Batch column ($1/$6 and
    # $0.10/$0.60). roomkit calls the synchronous API, so the catalog carries
    # the standard rate from OpenAI's pricing page (2026-08-05).
    "gpt-5.6-terra": "mirror quotes the Batch rate; roomkit bills the standard one",
    "gpt-5.6-luna": "mirror quotes the Batch rate; roomkit bills the standard one",
    # No seller to agree with. Eighteen hosts serve this open-weights model
    # through OpenRouter between $0.42 and $1.74 per million input, and the
    # top-level quote follows whichever endpoint routing prefers: $0.435 on
    # 2026-08-05, $0.63168 on the 11th, $1.168 on the 13th. Refreshing the
    # catalog to match is a treadmill that lands on a different number every
    # release, so the entry states DeepSeek's own endpoint and stays put.
    "deepseek/deepseek-v4-pro": "multi-host model; upstream quotes the routed endpoint",
    # Same fact from the other side. RoomKit's deepseek provider calls
    # DeepSeek's own endpoint, so its catalog carries DeepSeek's own rates
    # (api-docs.deepseek.com pricing, 2026-08-14) while the mirror quotes
    # whichever of its eighteen hosts routing picked — above the vendor for
    # pro, below it for flash, and a different number every week. Specifically
    # the catalog carries the peak column of the peak/off-peak schedule
    # effective 2026-08-16 16:00 UTC, which is the undiscounted rate; an
    # off-peak call bills half. Note what these two entries cost: a suppressed
    # model is invisible to the price gate in *both* directions, so a genuine
    # DeepSeek repricing will not be reported here either.
    "deepseek-v4-pro": "catalog states DeepSeek's own endpoint; upstream quotes a routed host",
    "deepseek-v4-flash": "catalog states DeepSeek's own endpoint; upstream quotes a routed host",
    # Alibaba runs near-permanent limited-time promotions and the mirror resells
    # at a discounted rate (qwen3.7-plus at exactly the 20% off price, the other
    # two at rates matching no published column). ModelPricing carries one list
    # rate, so the catalog states Alibaba's international list price
    # (billing-for-model-studio, 2026-08-14) and the promotion lands as an
    # under-charge. The same entries also cover cache write, which upstream
    # quotes at Alibaba's 125% explicit-cache-creation rate: this provider never
    # creates an explicit cache, so the catalog leaves that rate unset.
    "qwen3.7-max": "mirror resells at a discounted rate; catalog carries Alibaba's list price",
    "qwen3.7-plus": "mirror resells at the 20%-off promotion; catalog carries the list price",
    "qwen3.6-flash": "mirror resells at a discounted rate; catalog carries Alibaba's list price",
    # A launch promotion, the shape of the mirror's gpt-5.6-sol promotion
    # (2026-08-18 to 2026-10-15, its entry dropped once it ended): the mirror quotes
    # $1.6/$4.8/$0.4 against xAI's $2/$6/$0.5 — exactly 20% off all three rates,
    # three days after the model shipped, while its own grok-4.6 slug still
    # matches the card to the cent. RoomKit's xai provider calls api.x.ai, so
    # the catalog carries xAI's list price (docs.x.ai/developers/models,
    # 2026-09-21). Like every entry here this blinds the gate in both
    # directions: a genuine xAI repricing of 4.7 will not be reported either.
    "grok-4.7": "mirror runs a launch promo at 20% off; roomkit bills xAI's list rate",
    # The mirror's own launch discount (its endpoints carry ``discount: 0.5``):
    # Mistral's pricing page, launch post and release note all quote the
    # catalog's rate, with no promotion (2026-12-18).
    "mistral-5-flash": "mirror runs a launch discount; roomkit bills Mistral's own rate",
    "mistral-5-nano": "mirror runs a launch discount; roomkit bills Mistral's own rate",
    # The other way round: the mirror quotes $0.825/$4.125/$0.0825, exactly 10%
    # over every rate Google's pricing page states for the standard paid tier
    # ($0.75/$3.75/$0.075 through December 31, 2026; page last updated
    # 2026-10-15, read 2026-10-16). RoomKit's gemini provider calls Google's API,
    # so the catalog carries Google's rate. The January doubling is already a
    # scheduled re-read in providers/gemini/models.py; this entry blinds the
    # gate to any other repricing until then.
    "gemini-3.8-flash": "mirror quotes 10% over Google's rate; catalog carries Google's own",
    # The mirror's top-level quote for gpt-5.6-sol ($4.4/$22/$0.44/$5.5) is a
    # regional endpoint's: Azure US and EU and Bedrock us-east-1 bill OpenAI's
    # 10% data-residency uplift, while OpenRouter's own OpenAI endpoint, Azure
    # global and Bedrock global bill $4/$20/$0.40/$5 (its /endpoints listing,
    # 2026-11-12), the Standard rate on OpenAI's pricing page the same day.
    # RoomKit's openai provider calls OpenAI's API and OpenRouter routes to the
    # global endpoints, so both catalogs keep the Standard rate.
    "gpt-5.6-sol": "mirror quotes a regional host's 10% uplift; catalog carries Standard",
    "openai/gpt-5.6-sol": "mirror quotes a regional host's 10% uplift; catalog carries Standard",
}

# Per-field suppressions: a normalization where the upstream pricing object
# quotes only one component but RoomKit's disjoint usage counter must carry the
# complete charge, or a single rate the mirror gets wrong against the vendor's
# own price list.
PRICE_FIELD_DELIBERATE: dict[tuple[str, str, str], str] = {
    (
        "openrouter",
        "google/gemini-3.6-flash",
        "input_cache_write",
    ): "upstream quotes the 5-minute storage premium; RoomKit adds ordinary input",
    (
        "openrouter",
        "google/gemini-3.5-flash",
        "input_cache_write",
    ): "upstream quotes the 5-minute storage premium; RoomKit adds ordinary input",
    (
        "openrouter",
        "google/gemini-3.7-flash",
        "input_cache_write",
    ): "upstream quotes the 5-minute storage premium; RoomKit adds ordinary input",
}

# Upstream sometimes squeezes a charge with different units into its token
# pricing object. Those values cannot populate ModelPricing without producing
# a dimensionally wrong cost. Keep exceptions narrow: provider + exact field.
UNCOMPARABLE_PRICE_FIELDS: dict[tuple[str, str], str] = {
    ("gemini", "input_cache_write"): "Google bills cache storage by token-hour, not per write",
    # Same Google billing fact, and the exception is keyed per catalog so the
    # image lineup needs its own entry rather than inheriting the chat one.
    ("gemini-image", "input_cache_write"): (
        "Google bills cache storage by token-hour, not per write"
    ),
}

# (ModelPricing attribute, upstream pricing key, label) — upstream quotes USD
# per token, the catalog quotes USD per million.
_TEXT_PRICE_FIELDS = (
    ("input_per_million", "prompt", "input"),
    ("output_per_million", "completion", "output"),
    ("cache_read_per_million", "input_cache_read", "cache read"),
    ("cache_write_per_million", "input_cache_write", "cache write"),
)

# An image catalog carries the text rates too — an image model charges for the
# prompt that describes the picture. `image` is the vendor's image-input rate;
# for every model mirrored here it is quoted per token and equals `prompt`
# exactly, so it compares on the same scale as the rest.
_IMAGE_PRICE_FIELDS = (
    *_TEXT_PRICE_FIELDS,
    ("image_input_per_million", "image", "image input"),
    ("image_output_per_million", "image_output", "image output"),
)

_PRICE_FIELDS_BY_MODALITY = {
    "text": _TEXT_PRICE_FIELDS,
    "image": _IMAGE_PRICE_FIELDS,
}

# A dateless alias (`mistral-large-latest`) or a dated snapshot
# (`claude-haiku-4-5-20251001`) is a form the vendor accepts but a mirror does
# not republish, so absence upstream says nothing about it.
_SNAPSHOT_RE = re.compile(r"-\d{8}$")


@dataclass
class Findings:
    """Everything one catalog turned up, split by severity."""

    drift: list[str] = field(default_factory=list)
    price: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    gone: list[str] = field(default_factory=list)
    expected: int = 0
    """Divergences suppressed by ``DELIBERATE`` / ``MIRROR_ONLY`` /
    ``PRICE_DELIBERATE`` / the field-level price exceptions. Counted so a
    growing pile of exceptions stays visible instead of hiding in the source."""

    @property
    def errors(self) -> list[str]:
        return self.drift + self.price + self.missing


def normalize(model_id: str) -> str:
    """Fold the punctuation vendors and mirrors disagree on.

    Anthropic writes ``claude-opus-4-8`` where OpenRouter writes
    ``claude-opus-4.8``; the two name one model.
    """
    return model_id.lower().replace(".", "-")


def is_alias(model_id: str) -> bool:
    """Whether an id is an alias or dated snapshot rather than a base id."""
    return model_id.endswith("-latest") or bool(_SNAPSHOT_RE.search(model_id))


def family(model_id: str) -> str:
    """The leading family token — ``gemini`` in ``gemini-3.6-flash``.

    Used to keep a vendor's open-weights lines out of its hosted-API catalog:
    Google publishes ``gemma-*`` under the same upstream namespace as
    ``gemini-*``, and only one of those belongs here.
    """
    return re.split(r"[-.]", model_id, maxsplit=1)[0]


def price_findings(
    label: str, model: ModelInfo, upstream: dict[str, Any], modality: str = "text"
) -> list[str]:
    """Compare the rates a catalog entry states against upstream's quote.

    A positive upstream quote that the catalog leaves unset is a finding. The
    only exceptions are explicit provider/field pairs whose units cannot be
    represented by :class:`ModelPricing`.
    """
    if model.pricing is None:
        return []
    quoted = upstream.get("pricing") or {}
    findings: list[str] = []
    for attribute, key, name in _PRICE_FIELDS_BY_MODALITY[modality]:
        if (label, model.id, key) in PRICE_FIELD_DELIBERATE:
            continue
        ours = getattr(model.pricing, attribute)
        theirs = quoted.get(key)
        if theirs in (None, ""):
            continue
        upstream_rate = float(theirs) * 1_000_000
        if ours is None:
            if upstream_rate == 0 or (label, key) in UNCOMPARABLE_PRICE_FIELDS:
                continue
            findings.append(
                f"{label}: {model.id} has no {name} rate but upstream quotes ${upstream_rate:g}/M"
            )
            continue
        if not math.isclose(ours, upstream_rate, rel_tol=1e-6):
            findings.append(
                f"{label}: {model.id} {name} ${ours:g}/M but upstream quotes ${upstream_rate:g}/M"
            )
    return findings


def expected_price_divergences(
    label: str, model: ModelInfo, upstream: dict[str, Any], modality: str = "text"
) -> int:
    """Count explicit field-level suppressions that apply to this quote."""
    if model.pricing is None:
        return 0
    quoted = upstream.get("pricing") or {}
    expected = 0
    for attribute, key, _name in _PRICE_FIELDS_BY_MODALITY[modality]:
        theirs = quoted.get(key)
        if theirs in (None, ""):
            continue
        if (label, model.id, key) in PRICE_FIELD_DELIBERATE or (
            getattr(model.pricing, attribute) is None
            and float(theirs) != 0
            and (label, key) in UNCOMPARABLE_PRICE_FIELDS
        ):
            expected += 1
    return expected


def belongs_to(item: dict[str, Any], modality: str) -> bool:
    """Whether an upstream model belongs to the slice a catalog compares against.

    The two slices are not symmetric, because roomkit's catalogs are not. An
    image model advertises ``["image", "text"]`` — it narrates what it drew —
    so the image slice is "can output an image", while the text slice is "text
    is *all* it outputs". Reading both as "contains the modality" would file
    every image model in the chat catalog too, and report it missing there.
    """
    modalities = (item.get("architecture") or {}).get("output_modalities") or []
    if modality == "text":
        return modalities == ["text"]
    return modality in modalities


def _fetch(url: str, timeout: float = 30.0, *, size: int | None = None) -> bytes:
    request = urllib.request.Request(  # noqa: S310
        url, headers={"User-Agent": "roomkit-check-models"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310  # nosec B310
        if size is None:
            return response.read()
        data = response.read(size + 1)
        if len(data) != size:
            raise ValueError(f"expected {size} bytes, received {len(data)}")
        return data


def fetch_upstream(url: str = UPSTREAM_URL, timeout: float = 30.0) -> list[dict[str, Any]]:
    """Return every upstream model that declares an output modality.

    One call per ``Catalog.source`` URL; within a listing,
    :func:`belongs_to` splits the text and image slices. Raises on any fetch
    failure.
    """
    payload = json.loads(_fetch(url, timeout))
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list) or not data:
        raise ValueError(f"{url} returned no model data")
    return [item for item in data if (item.get("architecture") or {}).get("output_modalities")]


def _release_assets(url: str) -> dict[str, dict[str, Any]]:
    payload = json.loads(_fetch(url))
    assets = payload.get("assets") if isinstance(payload, dict) else None
    if not isinstance(assets, list) or not all(
        isinstance(a, dict) and isinstance(a.get("name"), str) for a in assets
    ):
        raise ValueError("invalid GitHub release metadata")
    return {a["name"]: a for a in assets}


def _asset_sha256(file: ModelFile, asset: dict[str, Any]) -> str:
    digest = asset.get("digest")
    if isinstance(digest, str) and re.fullmatch("sha256:[0-9a-f]{64}", digest):
        return digest.removeprefix("sha256:")
    # Older assets such as GTCRN have no GitHub digest. Only fetch small
    # files directly, with a hard limit even if the release changes mid-check.
    size = asset.get("size")
    if not isinstance(size, int) or not 0 < size <= 2 * 1024 * 1024:
        raise ValueError("no published SHA-256 and no file size within the 2 MiB limit")
    return hashlib.sha256(_fetch(file.url, size=size)).hexdigest()


def check_local_models() -> int:
    """Check mutable GitHub release assets once per tag, without installing anything."""
    releases: dict[str, list[tuple[str, ModelFile]]] = {}
    for model in list_local_models():
        for file in model.files:
            match = _GITHUB_RELEASE.fullmatch(file.url)
            if match is None:
                continue  # The Hugging Face URLs pin a specific commit.
            repo, tag = match.groups()
            url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
            releases.setdefault(url, []).append((model.name, file))

    verified = stale = unchecked = 0
    for url, files in releases.items():
        try:
            assets = _release_assets(url)
        except _FETCH_ERRORS as exc:
            logger.warning("Could not verify %s (%s)", url, exc)
            unchecked += len(files)
            continue
        for name, file in files:
            asset = assets.get(file.name)
            if asset is None:
                logger.error("STALE    %s — missing release asset %s", name, file.url)
                stale += 1
                continue
            try:
                actual = _asset_sha256(file, asset)
            except _FETCH_ERRORS as exc:
                logger.warning("Could not verify %s (%s)", file.url, exc)
                unchecked += 1
                continue
            if actual != file.sha256:
                logger.error(
                    "STALE    %s — %s expected SHA-256 %s, found %s",
                    name,
                    file.url,
                    file.sha256,
                    actual,
                )
                stale += 1
            else:
                verified += 1
    logger.info(
        "GitHub local model files — %d verified, %d stale, %d unverified.",
        verified,
        stale,
        unchecked,
    )
    if stale:
        logger.error(
            "Verify the changed files before updating the roomkit-providers local model catalogue."
        )
        return 1
    return 2 if unchecked else 0


def check_catalog(catalog: Catalog, upstream: list[dict[str, Any]]) -> Findings:
    """Compare one curated catalog against the upstream slice for its vendor."""
    label, prefix = catalog.label, catalog.prefix
    module, _, name = catalog.module.rpartition(".")
    curated = getattr(import_module(module), name).available_models()
    found = Findings()

    # Upstream models for this vendor and modality, keyed by the normalized
    # bare id.
    scope = {}
    for item in upstream:
        raw = str(item.get("id", ""))
        if ":" in raw or not raw.startswith(prefix):
            continue
        if not belongs_to(item, catalog.modality):
            continue
        bare = raw if catalog.prefixed else raw[len(prefix) :]
        scope[normalize(bare)] = item

    newest_known_by_family: dict[str, int] = {}

    for model in curated:
        match = scope.get(normalize(model.id))
        if match is None:
            if model.id in DELIBERATE:
                found.expected += 1
            elif not model.deprecated and not is_alias(model.id):
                found.gone.append(f"{label}: {model.id} not listed upstream — retired?")
            continue
        model_family = family(normalize(model.id))
        newest_known_by_family[model_family] = max(
            newest_known_by_family.get(model_family, 0),
            int(match.get("created") or 0),
        )
        window = match.get("context_length")
        if model.id in DELIBERATE:
            found.expected += 1
        elif model.context_window is not None and window and model.context_window != window:
            found.drift.append(
                f"{label}: {model.id} context_window={model.context_window:,} "
                f"but upstream reports {window:,}"
            )
        # Rates are checked even where the window is a known divergence: the
        # two disagree for unrelated reasons, and a suppressed window should
        # not silence a wrong price.
        if model.id in PRICE_DELIBERATE:
            found.expected += 1
        else:
            found.expected += expected_price_divergences(label, model, match, catalog.modality)
            found.price.extend(price_findings(label, model, match, catalog.modality))

    if not (catalog.track_new and newest_known_by_family):
        return found

    curated_ids = {normalize(m.id) for m in curated}
    for key, item in sorted(scope.items(), key=lambda kv: -int(kv[1].get("created") or 0)):
        item_family = family(key)
        newest_known = newest_known_by_family.get(item_family)
        if key in curated_ids or newest_known is None:
            continue
        if key.endswith(_ROUTING_SUFFIXES):
            continue
        if item["id"] in MIRROR_ONLY:
            found.expected += 1
            continue
        if int(item.get("created") or 0) > newest_known:
            # The images listing carries no context window, so the suffix is
            # only meaningful for a text-sourced catalog.
            window = item.get("context_length")
            suffix = f" (context {window:,})" if window else ""
            found.missing.append(
                f"{label}: {item['id']} is newer than the catalogued {item_family} family{suffix}"
            )
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=UPSTREAM_URL, help="upstream models endpoint")
    parser.add_argument(
        "--images-url", default=IMAGES_UPSTREAM_URL, help="upstream image models endpoint"
    )
    parser.add_argument(
        "--local-only", action="store_true", help="check only local model files on GitHub"
    )
    args = parser.parse_args()

    local = check_local_models()
    if args.local_only:
        return local
    providers = _check_providers({"models": args.url, "images": args.images_url})
    # A verified mismatch must still block a release when the other service is down.
    return 1 if 1 in (local, providers) else max(local, providers)


def _check_providers(urls: dict[str, str]) -> int:
    upstream_by_source: dict[str, list[dict[str, Any]]] = {}
    try:
        for source in sorted({c.source for c in CATALOGS}):
            upstream_by_source[source] = fetch_upstream(urls[source])
    except _FETCH_ERRORS as exc:
        print(f"could not reach upstream: {exc}", file=sys.stderr)
        print("model catalogs NOT verified", file=sys.stderr)
        return 2

    errors: list[str] = []
    warnings: list[str] = []
    expected = 0
    for catalog in CATALOGS:
        found = check_catalog(catalog, upstream_by_source[catalog.source])
        errors.extend(found.errors)
        warnings.extend(found.gone)
        expected += found.expected

    for label, reason in UNMIRRORED_CATALOGS.items():
        print(f"unmirrored  {label}: {reason}")
    for warning in warnings:
        print(f"warning  {warning}")
    for error in errors:
        print(f"STALE    {error}")

    noted = f", {expected} known divergence(s) allowed" if expected else ""
    if errors:
        print(
            f"\n{len(errors)} finding(s){noted}. Confirm each against the vendor's own docs — "
            "this reads a mirror — then update providers/*/models.py, or record the "
            "divergence in scripts/check_models.py with its reason.",
            file=sys.stderr,
        )
        return 1

    unmirrored = (
        f", {len(UNMIRRORED_CATALOGS)} catalog(s) with no mirror" if UNMIRRORED_CATALOGS else ""
    )
    fetched = sum(len(models) for models in upstream_by_source.values())
    print(
        f"{len(CATALOGS)} model catalogs match upstream "
        f"({fetched} models fetched{noted}{unmirrored})."
    )
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    sys.exit(main())
