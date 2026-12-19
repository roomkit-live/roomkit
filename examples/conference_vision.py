"""Ask about a shared screen in an offline conference (RFC §12.10.4).

Run with `uv run python examples/conference_vision.py`. The mock vision
provider supplies a fixed description so the example needs no camera.
"""

from __future__ import annotations

import asyncio

from roomkit import (
    AIChannel,
    ChannelCategory,
    ConferenceChannel,
    InboundMessage,
    MockConferenceBackend,
    RoomKit,
    TextContent,
    TrackKind,
    WebSocketChannel,
)
from roomkit.providers.ai import MockAIProvider
from roomkit.video import VideoFrame
from roomkit.video.vision import MockVisionProvider


async def main() -> None:
    backend = MockConferenceBackend()
    conference = ConferenceChannel(
        "meeting",
        backend=backend,
        vision=MockVisionProvider(
            descriptions=["A diagram of the water cycle."], labels=[["diagram"]]
        ),
        vision_kinds=[TrackKind.SCREEN_SHARE],
    )
    agent = MockAIProvider(responses=["Alice is sharing a water cycle diagram."])
    async with RoomKit() as kit:
        kit.register_channel(conference)
        kit.register_channel(WebSocketChannel("chat"))
        kit.register_channel(AIChannel("agent", provider=agent))
        await kit.create_room("class")
        await kit.attach_channel("class", "meeting")
        await kit.attach_channel("class", "chat")
        await kit.attach_channel("class", "agent", category=ChannelCategory.INTELLIGENCE)

        ready = asyncio.Event()

        @kit.on("video_vision_result")
        async def on_result(event: object) -> None:
            ready.set()

        await backend.simulate_participant_joined("class", "alice")
        screen = await backend.simulate_track_published("class", "alice", TrackKind.SCREEN_SHARE)
        frame = VideoFrame(data=bytes(3), width=1, height=1, codec="raw_rgb24")
        await backend.simulate_video(screen, frame)
        await asyncio.wait_for(ready.wait(), timeout=3)
        assert not agent.calls
        print("Screen analysed. The agent is waiting for a question.")
        await kit.process_inbound(
            InboundMessage(
                channel_id="chat",
                sender_id="bob",
                content=TextContent(body="What is Alice showing?"),
            ),
            room_id="class",
        )
        prompt = str(agent.calls[-1].messages[-1].content)
        assert "Screen share of alice: A diagram of the water cycle." in prompt
        print(prompt)


if __name__ == "__main__":
    asyncio.run(main())
