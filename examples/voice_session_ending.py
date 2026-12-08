"""A call that ends by itself: after a silence, or when the model hangs up.

    uv run python examples/voice_session_ending.py

``SessionEnding`` has a voice channel end a session nobody uses any more.
Silence is not counted while the assistant speaks, nor while a tool or a
delegated task runs. ``hang_up()`` is what a hang-up tool calls: it returns at
once, the model says goodbye, then the session ends. ``voice_session_ended``
tells why.

Runs on the mock provider, so it needs no key and no microphone, with delays
of a second. ``VoiceChannel`` takes the same option and offers the same method.
A real call would rather use ``SessionEnding(silence_seconds=20,
max_duration_seconds=900)``.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from shared import setup_logging

from roomkit import RealtimeVoiceChannel, RoomKit
from roomkit.voice import SessionEnding
from roomkit.voice.realtime import MockRealtimeProvider, MockRealtimeTransport

logger = setup_logging("voice_session_ending")

HANG_UP = {
    "name": "hang_up",
    "description": "End the call once the user says goodbye or needs nothing more.",
    "parameters": {"type": "object", "properties": {}},
}
HALF_A_SECOND = b"\x00\x10" * 12000


async def run() -> list[str | None]:
    """Two calls; the reason each one ended."""
    kit = RoomKit()
    provider = MockRealtimeProvider()
    reasons: list[str | None] = []
    ended = asyncio.Event()

    async def handle_tool(name: str, arguments: dict) -> str:
        for session in channel.get_room_sessions("call"):
            await channel.hang_up(session)
        return "Say goodbye in a few words. The call ends after that."

    channel = RealtimeVoiceChannel(
        "voice",
        provider=provider,
        transport=MockRealtimeTransport(),
        tools=[HANG_UP],
        tool_handler=handle_tool,
        session_ending=SessionEnding(silence_seconds=1, max_duration_seconds=60),
    )
    kit.register_channel(channel)

    @kit.on("voice_session_ended")
    async def on_ended(event) -> None:  # noqa: ANN001
        reasons.append(event.data.get("reason"))
        ended.set()

    await kit.create_room(room_id="call")
    await kit.attach_channel("call", "voice")

    logger.info("First call: the user asks something, then walks away")
    session = await channel.start_session("call", "user", None)
    await provider.simulate_transcription(session, "Quelle heure est-il ?", "user", True)
    await provider.simulate_response_start(session)
    await provider.simulate_audio(session, HALF_A_SECOND)
    await provider.simulate_response_end(session)
    await ended.wait()
    logger.info("Ended: %s", reasons[-1])

    logger.info("Second call: the user says goodbye, and the model hangs up")
    ended.clear()
    session = await channel.start_session("call", "user", None)
    await provider.simulate_transcription(session, "Merci, au revoir.", "user", True)
    await provider.simulate_tool_call(session, "call-1", "hang_up", {})
    await provider.simulate_response_start(session)
    await provider.simulate_audio(session, HALF_A_SECOND)
    await provider.simulate_response_end(session)
    await ended.wait()
    logger.info("Ended: %s", reasons[-1])

    await kit.close()
    return reasons


if __name__ == "__main__":
    assert asyncio.run(run()) == ["silence", "hang_up"]
