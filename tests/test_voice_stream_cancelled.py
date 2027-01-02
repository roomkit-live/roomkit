"""A voice says no more of an answer that a steering ``Cancel`` ended (RFC §12.2 step 13s)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest

from roomkit import RoomKit, VoiceChannel
from roomkit.models.channel import ChannelBinding
from roomkit.models.context import RoomContext
from roomkit.models.enums import ChannelType, EventType, HookExecution, HookTrigger
from roomkit.models.event import EventSource, RoomEvent, TextContent, ToolCallContent
from roomkit.models.hook import HookResult
from roomkit.models.room import Room
from roomkit.models.streaming import LoopEndMarker
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.base import AudioChunk
from roomkit.voice.tts.base import TTSProvider
from roomkit.voice.tts.filters import StripInternalTags

TABLE = "Your table by the window is ready now."
MENU = "The menu of the day is on the wall."
CUT = "The kitchen closes"


class _TTS(TTSProvider):
    """Reads each sentence as it comes; the first voice it is asked for can
    hold its second one until :attr:`go` is set."""

    def __init__(self, *, slow_first: bool = False) -> None:
        self.calls: list[list[str]] = []
        self.go = asyncio.Event()
        self._slow_first = slow_first

    @property
    def supports_streaming_input(self) -> bool:
        return True

    async def synthesize(self, text: str, *, voice: str | None = None) -> object:
        raise NotImplementedError

    async def synthesize_stream(
        self, text: str, *, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        self.calls.append([text])
        yield AudioChunk(data=b"\x00\x01" * 8, sample_rate=16000)

    async def synthesize_stream_input(
        self, text_stream: AsyncIterator[str], *, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        slow = self._slow_first and not self.calls
        received: list[str] = []
        self.calls.append(received)
        async for sentence in text_stream:
            received.append(sentence)
            yield AudioChunk(data=b"\x00\x01" * 8, sample_rate=16000)
            if slow:
                await self.go.wait()


class _Line:
    """A room whose voice channel is handed a stream by the test."""

    def __init__(self, tts: _TTS, **options: Any) -> None:
        self.tts, self.backend = tts, MockVoiceBackend()
        self.channel = VoiceChannel("voice", tts=tts, backend=self.backend, **options)
        self.kit = RoomKit(voice=self.backend)
        self.kit.register_channel(self.channel)
        self.reported: list[str] = []
        self.checked: list[str] = []

        @self.kit.hook(HookTrigger.AFTER_TTS, HookExecution.ASYNC)
        async def reported(text: str, context: RoomContext) -> None:
            self.reported.append(text)

    def check_sentences(self) -> None:
        @self.kit.hook(HookTrigger.BEFORE_TTS)
        async def checked(text: str, context: RoomContext) -> HookResult:
            self.checked.append(text)
            return HookResult.allow()

    async def open(self, sessions: int = 1) -> None:
        self.room = await self.kit.create_room()
        await self.kit.attach_channel(self.room.id, "voice")
        for i in range(sessions):
            await self.kit.join(self.room.id, "voice", participant_id=f"user-{i}")

    def row(self, kind: EventType, content: Any, **metadata: Any) -> RoomEvent:
        return RoomEvent(
            room_id=self.room.id,
            source=EventSource(channel_id="ai", channel_type=ChannelType.AI),
            type=kind,
            content=content,
            metadata=metadata,
        )

    def text(self, body: str, **metadata: Any) -> RoomEvent:
        return self.row(EventType.MESSAGE, TextContent(body=body), **metadata)

    async def play(self, stream: AsyncIterator[Any]) -> None:
        binding = ChannelBinding(
            room_id=self.room.id, channel_id="voice", channel_type=ChannelType.VOICE
        )
        context = RoomContext(room=Room(id=self.room.id), bindings=[binding])
        await self.channel.deliver_stream(stream, self.text(""), binding, context)

    def transcripts(self) -> list[str]:
        return [t for _, t, role in self.backend.sent_transcriptions if role == "assistant"]


async def _items(*items: Any) -> AsyncIterator[Any]:
    for item in items:
        yield item


CANCELLED = LoopEndMarker(reason="cancelled", rounds=0, usage={})


# An ACP agent's turn says how it ended in its stop reason, and hands no end.
ACP_STOPPED = {"acp": {"prompt_returned": True, "stop_reason": "cancelled"}}


@pytest.mark.parametrize("handed", ["row and end", "end alone", "acp row"])
@pytest.mark.parametrize("hooked", [False, True])
async def test_the_unfinished_sentence_is_not_said(handed: str, hooked: bool) -> None:
    line = _Line(_TTS())
    if hooked:
        line.check_sentences()
    await line.open()
    written = f"{TABLE} {CUT}"
    end = {
        "row and end": [line.text(written, cancelled=True), CANCELLED],
        "end alone": [CANCELLED],
        "acp row": [line.text(written, **ACP_STOPPED)],
    }[handed]
    await line.play(_items(f"{TABLE} ", CUT, *end))
    assert line.tts.calls == [[TABLE]]
    assert line.transcripts() == [TABLE]
    assert line.reported == [TABLE]
    assert line.checked == ([TABLE] if hooked else [])
    await line.kit.close()


async def test_the_same_answer_left_alone_is_said_to_its_end() -> None:
    line = _Line(_TTS())
    await line.open()
    end = LoopEndMarker(reason="completed", rounds=0, usage={})
    await line.play(_items(f"{TABLE} ", CUT, line.text(f"{TABLE} {CUT}"), end))
    assert line.tts.calls == [[TABLE, CUT]]
    assert line.reported == [f"{TABLE} {CUT}"]
    await line.kit.close()


async def test_an_answer_cut_before_its_first_sentence_leaves_nothing() -> None:
    line = _Line(_TTS())
    await line.open()
    await line.play(_items(CUT, line.text(CUT, cancelled=True), CANCELLED))
    assert [s for call in line.tts.calls for s in call] == []
    assert line.transcripts() == []
    assert line.reported == []
    await line.kit.close()


async def test_what_a_text_filter_holds_is_not_said() -> None:
    line = _Line(_TTS(), tts_filter=StripInternalTags())
    await line.open()
    # The filter holds "[int", which may open a span it removes.
    await line.play(_items(f"{TABLE} ", "Bring a coat [int", CANCELLED))
    assert line.tts.calls == [[TABLE]]
    await line.kit.close()


async def test_the_text_before_a_call_is_still_said() -> None:
    line = _Line(_TTS())
    await line.open()
    call = line.row(
        EventType.TOOL_CALL_START, ToolCallContent(tool_id="c1", tool_name="look", arguments={})
    )
    await line.play(
        _items("Let me look", line.text("Let me look"), call, CUT, line.text(CUT, cancelled=True))
    )
    assert line.tts.calls == [["Let me look"]]
    assert line.transcripts() == ["Let me look"]
    await line.kit.close()


async def test_a_sentence_a_slower_voice_has_not_read_is_not_handed_to_it() -> None:
    line = _Line(_TTS(slow_first=True))
    await line.open(sessions=2)
    ended = asyncio.Event()

    async def stream() -> AsyncIterator[Any]:
        yield f"{TABLE} "
        yield f"{MENU} "
        yield CUT
        yield line.text(f"{TABLE} {MENU} {CUT}", cancelled=True)
        ended.set()
        yield CANCELLED

    playing = asyncio.create_task(line.play(stream()))
    await asyncio.wait_for(ended.wait(), 2)
    line.tts.go.set()
    await asyncio.wait_for(playing, 2)
    assert line.tts.calls == [[TABLE], [TABLE, MENU]]
    # Each caller reads what they heard; the hook, the most that was said.
    assert sorted(line.transcripts()) == [TABLE, f"{TABLE} {MENU}"]
    assert line.reported == [f"{TABLE} {MENU}"]
    await line.kit.close()


@pytest.mark.parametrize("ended", [{}, {"cancelled": True}, ACP_STOPPED])
async def test_a_stored_answer_is_said_unless_it_was_cancelled(ended: dict[str, Any]) -> None:
    line = _Line(_TTS())
    await line.open()
    binding = ChannelBinding(
        room_id=line.room.id, channel_id="voice", channel_type=ChannelType.VOICE
    )
    context = RoomContext(room=Room(id=line.room.id), bindings=[binding])
    await line.channel.deliver(line.text(TABLE, **ended), binding, context)
    assert line.reported == ([] if ended else [TABLE])
    await line.kit.close()
