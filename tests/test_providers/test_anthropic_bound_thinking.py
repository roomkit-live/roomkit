"""A replayed reasoning block whose request changed before it (RMK-2628).

A recent Claude model binds each reasoning block to the system prompt, the tools
and the messages before it, and may answer 400 to a request that replays one
after any of them changed: a tool a hook withdrew between two rounds.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from roomkit.providers.ai.base import (
    AIContext,
    AIMessage,
    AIThinkingPart,
    AIToolCallPart,
    AIToolResultPart,
)
from roomkit.providers.anthropic import AnthropicAIProvider, AnthropicConfig
from tests.test_providers.chat_http import Chat

_BETA = "thinking-binding-controls-2026-08-01"
_DROPS = {"prefix_mismatch_behavior": "drop_block"}
_SIGNED = AIThinkingPart(thinking="hm", signature="S")


def _sent(
    model: str, *reasoning: AIThinkingPart, config: dict[str, Any] | None = None, **turn: Any
) -> dict[str, Any]:
    """The second request of a tool round that opened with *reasoning*."""
    call = AIToolCallPart(id="c1", name="stock", arguments={})
    messages = [
        AIMessage(role="user", content="How many?"),
        AIMessage(role="assistant", content=[*reasoning, call]),
        AIMessage(
            role="tool", content=[AIToolResultPart(tool_call_id="c1", name="stock", result="4")]
        ),
    ]
    chat = Chat(AnthropicAIProvider, AnthropicConfig(api_key="k", model=model, **(config or {})))
    request = asyncio.run(chat.request(AIContext(messages=messages, **turn)))
    body = json.loads(request.content)
    if "anthropic-beta" in request.headers:
        body["beta"] = request.headers["anthropic-beta"]
    return body


# The models that answered 400 to a block whose tools changed, asked to check it
# (2026-12-07); Claude Fable 5.2 does without being asked. The others took it.
@pytest.mark.parametrize(
    ("model", "checks"),
    [
        ("claude-fable-5-2", True),
        ("claude-fable-5-1", True),
        ("claude-opus-5-5", True),
        ("claude-sonnet-5-5", True),
        ("claude-haiku-5-5", True),
        ("claude-fable-5", False),
        ("claude-opus-5", False),
        ("claude-sonnet-5", False),
        ("claude-opus-4-8", False),
        ("claude-next-1", False),
    ],
)
@pytest.mark.parametrize(
    "block", [_SIGNED, AIThinkingPart(thinking="", redacted="opaque")], ids=["signed", "redacted"]
)
def test_a_model_that_checks_a_replayed_block_drops_it_instead_of_the_turn(
    model: str, checks: bool, block: AIThinkingPart
) -> None:
    stated, unstated = _sent(model, block, enable_thinking=True), _sent(model, block)

    shown = {"type": "adaptive", "display": "summarized"}
    assert stated["thinking"] == (shown | {"block_binding": _DROPS} if checks else shown)
    # Left out, these models reason as ``adaptive`` says.
    assert unstated.get("thinking") == (
        {"type": "adaptive", "block_binding": _DROPS} if checks else None
    )
    for sent in (stated, unstated):
        assert sent.get("beta") == (_BETA if checks else None)


@pytest.mark.parametrize(
    ("model", "blocks", "thinking", "config"),
    [
        ("claude-fable-5-2", [], True, None),
        ("claude-fable-5-2", [AIThinkingPart(thinking="unsigned")], True, None),
        ("claude-sonnet-5-5", [_SIGNED], False, None),
        (
            "claude-fable-5-2",
            [_SIGNED],
            True,
            {"base_url": "https://gateway.test", "use_adaptive_thinking": True},
        ),
    ],
    ids=["no-block", "unsigned-block", "reasoning-off", "behind-a-gateway"],
)
def test_any_other_request_is_sent_as_before(
    model: str, blocks: list[AIThinkingPart], thinking: bool, config: dict[str, Any] | None
) -> None:
    """``between_tools`` takes no other field, and a gateway gets the request
    it always got."""
    sent = _sent(model, *blocks, enable_thinking=thinking, config=config)
    assert "block_binding" not in sent["thinking"]
    assert "beta" not in sent


@pytest.mark.parametrize("name", ["anthropic-beta", "Anthropic-Beta"])
def test_the_betas_the_host_asked_for_are_kept(name: str) -> None:
    sent = _sent(
        "claude-fable-5-2", _SIGNED, config={"extra_headers": {name: "a-1,b-2", "X-Tenant": "t"}}
    )

    assert sent["beta"] == f"a-1,b-2,{_BETA}"
