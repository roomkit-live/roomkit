"""Keep stale observations out of the current turn's model replay (RFC §6.4)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from roomkit import AIChannel
from roomkit.providers.ai import AIContext, AIImagePart, AIToolResultPart, MockAIProvider
from roomkit.tools import ExclusiveToolGroup
from tests.test_early_tools import _Paused
from tests.test_tool_concurrency import _tools
from tests.test_tool_policy_exemptions import _calls, _turn

STALE = "[stale_tool_result] State changed. Read again before relying on this observation."


def _results(request: AIContext) -> list[AIToolResultPart]:
    return [
        part
        for message in request.messages
        if isinstance(message.content, list)
        for part in message.content
        if isinstance(part, AIToolResultPart)
    ]


@pytest.mark.parametrize(
    "mode", ["parallel", "barrier", "exclusive", "independent", "failure", "off"]
)
async def test_only_an_ordered_read_after_a_served_writer_stays_fresh(
    mode: str, streaming: bool
) -> None:
    names = ("before", "write", "after", "other")
    provider = MockAIProvider(
        streaming=streaming, ai_responses=_calls(*[(name, {}) for name in names])
    )
    concurrency: dict[str, Any] = {}
    if mode == "barrier":
        concurrency["write"] = "sequential"
    if mode in {"exclusive", "independent"}:
        group = ExclusiveToolGroup()
        concurrency = {
            "write": group,
            "after": group if mode == "exclusive" else ExclusiveToolGroup(),
        }

    async def handler(name: str, arguments: dict[str, Any]) -> str:
        if name == "write" and mode == "failure":
            raise ValueError("cancelled transaction")
        return name

    rules = {"write": {"before", "after"}}
    channel = AIChannel(
        "ai1",
        provider=provider,
        tool_handler=handler,
        tool_concurrency=concurrency,
        tool_invalidation=None if mode == "off" else rules,
    )
    rules["write"].clear()
    audit = await _turn(channel, _tools(*names))
    assert [audit.calls[i].result for i in (0, 2, 3)] == ["before", "after", "other"]
    before, writer, after, other = _results(provider.calls[1])
    assert before.result == ("before" if mode in {"failure", "off"} else STALE)
    assert after.result == (STALE if mode in {"parallel", "independent"} else "after")
    assert before.outcome == after.outcome == "served"
    assert not before.is_error and not after.is_error
    assert writer.is_error == (mode == "failure")
    assert other.result == "other"


async def test_configured_writer_waits_even_if_allowlisted_as_an_early_read() -> None:
    provider = _Paused("save", "read")
    seen: list[str] = []

    async def handler(name: str, arguments: dict[str, Any]) -> str:
        assert provider.finish.is_set()
        seen.append(name)
        return name

    channel = AIChannel(
        "ai1",
        provider=provider,
        early_tools={"save", "read"},
        tool_handler=handler,
        tool_invalidation={"save": {"read"}},
    )
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        tasks.create_task(_turn(channel, _tools("save", "read")))
        await provider.paused.wait()
        assert not seen
        provider.finish.set()
    assert seen == ["save", "read"]


async def test_invalidation_removes_image_payload_only_from_the_model_copy() -> None:
    provider = MockAIProvider(
        streaming=True, vision=True, ai_responses=_calls(("shot", {}), ("click", {}))
    )
    image = AIImagePart(url="data:image/png;base64,AAAA")

    async def handler(name: str, arguments: dict[str, Any]) -> Any:
        return [image] if name == "shot" else "clicked"

    channel = AIChannel(
        "ai1",
        provider=provider,
        tool_handler=handler,
        tool_invalidation={"click": {"shot"}},
        tool_concurrency={"click": "sequential"},
    )
    run = await _turn(channel, _tools("shot", "click"))
    assert run.calls[0].result != STALE
    assert _results(provider.calls[-1])[0].result == STALE


def test_invalidation_rejects_bare_names_and_empty_names() -> None:
    for rules in ({"write": "read"}, {"": ["read"]}, {"write": [""]}):
        with pytest.raises(ValueError, match="tool_invalidation"):
            AIChannel("ai1", provider=MockAIProvider(), tool_invalidation=rules)
