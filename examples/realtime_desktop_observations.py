"""A voice call opens Alice's contact while a capture is in flight (RFC §12.4).

Run `uv run python examples/realtime_desktop_observations.py` without a mic,
credentials or desktop access. Only the provider and the window are simulated.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from roomkit import (
    HookExecution,
    HookTrigger,
    RealtimeVoiceChannel,
    RoomContext,
    RoomKit,
    ToolCallEvent,
)
from roomkit.tools import ExclusiveToolGroup
from roomkit.voice import VoiceSession
from roomkit.voice.realtime import MockRealtimeProvider, MockRealtimeTransport

logger = logging.getLogger("voice-demo")


class Caller(MockRealtimeProvider):
    """Let the test drive the session at actual delivery boundaries."""

    def __init__(self) -> None:
        super().__init__()
        self.received = {key: asyncio.Event() for key in ("old", "open", "verify")}

    async def submit_tool_result(self, session: VoiceSession, call_id: str, result: str) -> None:
        await super().submit_tool_result(session, call_id, result)
        logger.info("Provider   %-7s %s", call_id, result)
        self.received[call_id].set()


async def main() -> None:
    provider = Caller()
    captured = asyncio.Event()
    heading = "Contacts"
    audit: dict[str, Any] = {}

    async def desktop(name: str, arguments: dict[str, Any]) -> str:
        nonlocal heading
        if name == "click":
            heading = "Alice"
            return "ack"
        if name != "read_window":
            raise ValueError(name)
        snapshot = heading
        captured.set()
        # Delay delivery of the first observation until the click has succeeded.
        await provider.received["open"].wait()
        return snapshot

    kit = RoomKit()
    channel = RealtimeVoiceChannel(
        "voice",
        provider=provider,
        transport=MockRealtimeTransport(),
        tools=[
            {"name": "read_window", "description": "Read the visible heading."},
            {"name": "click", "description": "Open Alice.", "changes_state": True},
        ],
        tool_handler=desktop,
        tool_concurrency={"read_window": ExclusiveToolGroup()},
        tool_invalidation={"click": {"read_window"}},
    )
    kit.register_channel(channel)

    @kit.hook(HookTrigger.ON_TOOL_CALL, execution=HookExecution.ASYNC)
    async def observe(event: ToolCallEvent, ctx: RoomContext) -> None:
        audit[event.tool_call_id] = event.result
        logger.info("Audit      %-7s %s", event.tool_call_id, event.result)

    try:
        await kit.create_room(room_id="contacts")
        await kit.attach_channel("contacts", "voice")
        session = await channel.start_session("contacts", "ada", "mock")
        async with asyncio.timeout(5):
            await provider.simulate_tool_call(session, "old", "read_window", {})
            await captured.wait()
            await provider.simulate_tool_call(session, "open", "click", {})
            await provider.received["old"].wait()
            # The caller explicitly asks for verification. No automatic retry.
            await provider.simulate_tool_call(session, "verify", "read_window", {})
            await provider.received["verify"].wait()
            await kit.hook_engine.drain_observers()
        delivered = {key: text for _, key, text in provider.tool_results}
        assert audit == {"old": "Contacts", "open": "ack", "verify": "Alice"}
        assert delivered["old"].startswith("[stale_tool_result]")
        assert delivered["open"] == "ack"
        assert delivered["verify"] == "Alice"
        assert len(provider.tool_results) == 3
    finally:
        await kit.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logger.setLevel(logging.INFO)
    asyncio.run(main())
