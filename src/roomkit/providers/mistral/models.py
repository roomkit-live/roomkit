"""Offline metadata for Mistral chat/multimodal models.

Hand-maintained list returned by ``MistralAIProvider.available_models`` — the
context windows roomkit needs before it can make a network call, not a claim
about what Mistral currently offers. Call ``MistralAIProvider.list_models()``
for that; it queries the account's models endpoint.

Sourced from the Mistral model cards (docs.mistral.ai/models), verified
2026-08-05.

Scope is general chat/multimodal models; embeddings, moderation, OCR, audio
(Voxtral), and code-completion (Codestral/Devstral) models are omitted. The whole
current Mistral 3 family is multimodal, and every member carries a 256k window
except Ministral 3 3B, which is half that. Mistral Large 4 and the Mistral 5
family (Flash and Nano, public preview since 2026-12-17) are multimodal too and
carry 1,048,576 tokens, verified 2026-12-18 on the account's ``/v1/models``,
where ``mistral-large-latest`` names Large 4. Mistral deprecated Large 3 and
Medium 3.5 on 2026-10-31 and retires them on 2027-04-30. The deprecated
128k-tier models leave ``context_window`` as ``None`` — Mistral documents them
only as "128k" without a firm token integer.

Both the dated ids and their ``-latest`` aliases are listed so either form
resolves here.

Prices come from Mistral's API pricing table (mistral.ai/pricing/api), read
2026-08-05. Prompt-cache reads on current models cost 10% of ordinary input;
cache population carries no separate per-token write rate.
``pixtral-large-latest`` carries no price at all: it reached its retirement
date (2026-05-31) and Mistral no longer quotes it — an absent price is the
honest answer, an invented one is not.
"""

from __future__ import annotations

from datetime import date

from roomkit.providers.ai.base import ModelInfo, ModelPricing

_CTX = 262_144
_VERIFIED = date(2026, 8, 5)

# Mistral Large 4's price on its model card and Mistral's pricing table
# (2026-11-01, unchanged on 2026-12-18), with no sale price beside it: half the
# list price the card showed on 2026-10-21. The entry states what Mistral charges on ``verified``,
# not a forecast.
_LARGE_4_PRICING = ModelPricing(
    input_per_million=0.70,
    output_per_million=2.10,
    cache_read_per_million=0.07,
    verified=date(2026, 12, 18),
)

# The Mistral 5 family's prices, from Mistral's pricing page and release note.
_FLASH_5_PRICING = ModelPricing(
    input_per_million=0.21,
    output_per_million=0.60,
    cache_read_per_million=0.025,
    verified=date(2026, 12, 18),
)
_NANO_5_PRICING = ModelPricing(
    input_per_million=0.105,
    output_per_million=0.30,
    cache_read_per_million=0.0125,
    verified=date(2026, 12, 18),
)

MODELS: list[ModelInfo] = [
    ModelInfo(
        id="mistral-5-flash",
        display_name="Mistral 5 Flash",
        context_window=1_048_576,
        supports_vision=True,
        pricing=_FLASH_5_PRICING,
    ),
    ModelInfo(
        id="mistral-5-0-flash",
        display_name="Mistral 5 Flash",
        context_window=1_048_576,
        supports_vision=True,
        pricing=_FLASH_5_PRICING,
    ),
    ModelInfo(
        id="mistral-5-nano",
        display_name="Mistral 5 Nano",
        context_window=1_048_576,
        supports_vision=True,
        pricing=_NANO_5_PRICING,
    ),
    ModelInfo(
        id="mistral-5-0-nano",
        display_name="Mistral 5 Nano",
        context_window=1_048_576,
        supports_vision=True,
        pricing=_NANO_5_PRICING,
    ),
    ModelInfo(
        id="mistral-large-4-0",
        display_name="Mistral Large 4",
        context_window=1_048_576,
        supports_vision=True,
        pricing=_LARGE_4_PRICING,
    ),
    ModelInfo(
        id="mistral-large-4",
        display_name="Mistral Large 4",
        context_window=1_048_576,
        supports_vision=True,
        pricing=_LARGE_4_PRICING,
    ),
    ModelInfo(
        id="mistral-large-latest",
        display_name="Mistral Large 4",
        context_window=1_048_576,
        supports_vision=True,
        pricing=_LARGE_4_PRICING,
    ),
    ModelInfo(
        id="mistral-large-2512",
        display_name="Mistral Large 3",
        context_window=_CTX,
        supports_vision=True,
        deprecated=True,
        pricing=ModelPricing(
            input_per_million=0.5,
            output_per_million=1.5,
            cache_read_per_million=0.05,
            verified=_VERIFIED,
        ),
    ),
    ModelInfo(
        id="mistral-medium-latest",
        display_name="Mistral Medium 3.5",
        context_window=_CTX,
        supports_vision=True,
        deprecated=True,
        pricing=ModelPricing(
            input_per_million=1.5,
            output_per_million=7.5,
            cache_read_per_million=0.15,
            verified=_VERIFIED,
        ),
    ),
    ModelInfo(
        id="mistral-medium-3-5",
        display_name="Mistral Medium 3.5",
        context_window=_CTX,
        supports_vision=True,
        deprecated=True,
        pricing=ModelPricing(
            input_per_million=1.5,
            output_per_million=7.5,
            cache_read_per_million=0.15,
            verified=_VERIFIED,
        ),
    ),
    ModelInfo(
        id="mistral-small-latest",
        display_name="Mistral Small 4",
        context_window=_CTX,
        supports_vision=True,
        pricing=ModelPricing(
            input_per_million=0.15,
            output_per_million=0.6,
            cache_read_per_million=0.015,
            verified=_VERIFIED,
        ),
    ),
    ModelInfo(
        id="mistral-small-2603",
        display_name="Mistral Small 4",
        context_window=_CTX,
        supports_vision=True,
        pricing=ModelPricing(
            input_per_million=0.15,
            output_per_million=0.6,
            cache_read_per_million=0.015,
            verified=_VERIFIED,
        ),
    ),
    ModelInfo(
        id="ministral-14b-latest",
        display_name="Ministral 3 14B",
        context_window=_CTX,
        supports_vision=True,
        pricing=ModelPricing(
            input_per_million=0.2,
            output_per_million=0.2,
            cache_read_per_million=0.02,
            verified=_VERIFIED,
        ),
    ),
    ModelInfo(
        id="ministral-8b-latest",
        display_name="Ministral 3 8B",
        context_window=_CTX,
        supports_vision=True,
        pricing=ModelPricing(
            input_per_million=0.15,
            output_per_million=0.15,
            cache_read_per_million=0.015,
            verified=_VERIFIED,
        ),
    ),
    ModelInfo(
        id="ministral-3b-latest",
        display_name="Ministral 3 3B",
        context_window=131_072,
        supports_vision=True,
        pricing=ModelPricing(
            input_per_million=0.1,
            output_per_million=0.1,
            cache_read_per_million=0.01,
            verified=_VERIFIED,
        ),
    ),
    ModelInfo(
        id="magistral-medium-latest",
        display_name="Magistral Medium 1.2",
        supports_vision=True,
        deprecated=True,
        pricing=ModelPricing(
            input_per_million=2.0,
            output_per_million=5.0,
            verified=_VERIFIED,
        ),
    ),
    ModelInfo(
        id="magistral-small-latest",
        display_name="Magistral Small 1.2",
        supports_vision=True,
        deprecated=True,
        pricing=ModelPricing(
            input_per_million=0.5,
            output_per_million=1.5,
            verified=_VERIFIED,
        ),
    ),
    ModelInfo(
        id="pixtral-large-latest",
        display_name="Pixtral Large",
        supports_vision=True,
        deprecated=True,
    ),
]
