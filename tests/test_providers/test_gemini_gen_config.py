"""Generation settings sent by Gemini's native chat client."""

from __future__ import annotations

from typing import Any

import pytest

from roomkit.providers.ai.base import AIContext, AIMessage
from roomkit.providers.gemini import GeminiAIProvider, GeminiConfig
from roomkit.providers.gemini.models import MODELS
from tests.test_providers.chat_http import Chat


def _generation(
    *, model: str = "gemini-2.5-flash", level: str | None = None, **turn: Any
) -> dict[str, Any]:
    config = GeminiConfig(api_key="test-key", model=model, thinking_level=level)
    context = AIContext(messages=[AIMessage(role="user", content="Hi")], **turn)
    return Chat(GeminiAIProvider, config).sent(context)["generationConfig"]


@pytest.mark.parametrize("budget", [0, 512, -1])
def test_explicit_budget_requests_summaries_only_when_enabled(budget: int) -> None:
    thinking = _generation(thinking_budget=budget)["thinkingConfig"]
    assert thinking["thinking_budget"] == budget
    assert bool(thinking.get("include_thoughts")) == (budget != 0)


@pytest.mark.parametrize("model", ["gemini-2.5-flash", "gemini-helium"])
def test_no_implicit_thinking_or_schema(model: str) -> None:
    gen = _generation(model=model)
    assert "thinkingConfig" not in gen
    assert "responseMimeType" not in gen
    assert "responseJsonSchema" not in gen


@pytest.mark.parametrize("off", [{"thinking_budget": 0}, {"reasoning_effort": "none"}])
def test_turn_disables_a_configured_level(off: dict[str, Any]) -> None:
    thinking = _generation(model="gemini-3.8-flash", level="high", **off)["thinkingConfig"]
    assert thinking["thinking_budget"] == 0
    assert "thinking_level" not in thinking


def test_positive_budget_keeps_configured_level() -> None:
    thinking = _generation(model="gemini-3.8-flash", level="high", thinking_budget=4096)[
        "thinkingConfig"
    ]
    assert thinking["thinking_level"] == "HIGH"
    assert "thinking_budget" not in thinking


@pytest.mark.parametrize("effort", ["minimal", "low", "medium", "high", "xhigh"])
def test_helium_levels_override_configuration(effort: str) -> None:
    model = next(m for m in MODELS if m.id == "gemini-helium")
    assert model.context_window == 1_048_576 and model.supports_vision
    assert model.pricing is not None and model.pricing.cache_read_per_million == 0.075
    thinking = _generation(model=model.id, level="medium", reasoning_effort=effort)[
        "thinkingConfig"
    ]
    assert thinking == {"include_thoughts": True, "thinking_level": effort.upper()}


@pytest.mark.parametrize(
    ("model", "effort", "expected"),
    [
        ("gemini-3.8-flash", "low", "LOW"),
        ("gemini-3.8-flash", "xhigh", "HIGH"),
        ("gemini-3.8-flash", "minimal", "LOW"),
        ("gemini-3.6-flash", "minimal", "MINIMAL"),
    ],
)
def test_the_turn_uses_the_nearest_available_level(model: str, effort: str, expected: str) -> None:
    thinking = _generation(model=model, level="high", reasoning_effort=effort)["thinkingConfig"]
    assert thinking["thinking_level"] == expected


def test_a_model_without_levels_is_sent_none() -> None:
    assert "thinkingConfig" not in _generation(reasoning_effort="low")


def test_enable_thinking_alone_turns_on_a_dynamic_budget() -> None:
    thinking = _generation(enable_thinking=True)["thinkingConfig"]
    assert thinking == {"include_thoughts": True, "thinking_budget": -1}


def test_schema_sets_json_mime_type_and_response_json_schema() -> None:
    schema = {
        "type": "object",
        "properties": {"label": {"type": "string", "enum": ["yes", "no"]}},
        "required": ["label"],
        "additionalProperties": False,
    }
    gen = _generation(response_schema=schema)
    assert gen["responseMimeType"] == "application/json"
    assert gen["responseJsonSchema"] == schema
