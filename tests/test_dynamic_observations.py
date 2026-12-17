"""Room-scoped views stay outside the replay and can wait for a newer frame."""

import asyncio
from typing import Any

import pytest

from roomkit import AIChannel, ModelObservation, ObservationPolicy, ObservationRequest
from roomkit.providers.ai import AIImagePart, MockAIProvider
from tests.test_tool_concurrency import _tools
from tests.test_tool_policy_exemptions import _calls, _turn


@pytest.mark.parametrize("failed", [False, True])
async def test_observations_follow_served_tools(streaming: bool, failed: bool) -> None:
    requests = []
    model = MockAIProvider(
        streaming=streaming,
        ai_responses=[_calls(("write", {}))[0], *_calls(("read", {}))],
    )

    async def observe(request: ObservationRequest) -> ModelObservation:
        requests.append(request)
        if len(requests) == 2:
            await asyncio.Event().wait()
        return ModelObservation(
            sequence=8,
            description="screen",
            image=AIImagePart(url="data:image/jpeg;base64,AA=="),
            metadata={"secret": "never send"},
        )

    async def handle(name: str, arguments: dict[str, Any]) -> str:
        if name == "write" and failed:
            raise ValueError("failed")
        return "ok"

    channel = AIChannel(
        "ai1",
        provider=model,
        tool_handler=handle,
        observations=ObservationPolicy(observe, frozenset({"write"}), timeout_seconds=0.02),
    )
    await _turn(channel, _tools("write", "read"))
    assert requests == [
        ObservationRequest("r1", "ai1", None, (), False),
        ObservationRequest("r1", "ai1", 8, () if failed else ("write",), not failed),
        ObservationRequest("r1", "ai1", 8, ("read",), not failed),
    ]
    assert [str(call.messages).count("AA==") for call in model.calls] == [1, 0, int(failed)]
    assert all("never send" not in str(call.messages) for call in model.calls)


async def test_sequence_is_per_turn() -> None:
    seen = []

    async def source(request: ObservationRequest) -> ModelObservation:
        seen.append(request.previous_sequence)
        return ModelObservation(sequence=10 - len(seen), description="current")

    model = MockAIProvider(responses=["yes", "yes"])
    channel = AIChannel("ai1", provider=model, observations=ObservationPolicy(source))
    await asyncio.gather(_turn(channel), _turn(channel))
    assert seen == [None, None]
    assert all(call.messages[-1].content == "current" for call in model.calls)
