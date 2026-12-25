"""SessionEnding and hang_up(): a voice channel ends a session by itself (RFC §12.2)."""

from __future__ import annotations

import asyncio
import heapq
import itertools
from collections.abc import AsyncIterator, Awaitable

import pytest
from roomkit_providers.voice import TwilioWebSocketBackend

from roomkit import RealtimeVoiceChannel, RoomKit, VoiceChannel, _clock
from roomkit.models.framework_event import FrameworkEvent
from roomkit.voice import (
    SessionEnding,
    SessionEndReason,
    VoiceBackend,
    VoiceSession,
    VoiceSessionState,
)
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.base import AudioChunk
from roomkit.voice.bridge import AudioBridgeConfig
from roomkit.voice.realtime.mock import MockRealtimeProvider, MockRealtimeTransport
from roomkit.voice.stt.mock import MockSTTProvider
from roomkit.voice.tts.mock import MockTTSProvider

SECOND = b"\x00\x10" * 24000


class PassingClock:
    """A clock the test moves: what sleeps on it wakes in order, as it passes."""

    def __init__(self) -> None:
        self._now = 0
        self._sleepers: list[tuple[int, int, asyncio.Future[None]]] = []
        self._order = itertools.count()

    def monotonic(self) -> float:
        return self._now / 1e9

    def monotonic_ns(self) -> int:
        return self._now

    async def sleep(self, seconds: float) -> None:
        future = asyncio.get_running_loop().create_future()
        wake = self._now + round(seconds * 1e9)
        heapq.heappush(self._sleepers, (wake, next(self._order), future))
        await future

    async def wait_for[T](self, awaitable: Awaitable[T], timeout: float | None) -> T:
        return await awaitable

    async def passes(self, seconds: float) -> None:
        end = self._now + round(seconds * 1e9)
        await settle()
        while self._sleepers and self._sleepers[0][0] <= end:
            self._now, _, future = heapq.heappop(self._sleepers)
            if not future.done():
                future.set_result(None)
            await settle()
        self._now = end
        await settle()


async def settle() -> None:
    for _ in range(30):
        await asyncio.sleep(0)


@pytest.fixture
async def clock() -> AsyncIterator[PassingClock]:
    with _clock.installed(PassingClock()) as installed:
        yield installed


class Call:
    """A realtime session, with the events that told of its end."""

    def __init__(self, ending: SessionEnding | None, *, full_duplex: bool = False) -> None:
        self.kit = RoomKit()
        self.provider = MockRealtimeProvider(full_duplex=full_duplex)
        self.release = asyncio.Event()
        self.channel = RealtimeVoiceChannel(
            "voice",
            provider=self.provider,
            transport=MockRealtimeTransport(),
            tool_handler=self._tool,
            tools=[{"name": "look", "description": "", "parameters": {"type": "object"}}],
            session_ending=ending,
        )
        self.ended: list[FrameworkEvent] = []
        self.session: VoiceSession

    async def _tool(self, name: str, arguments: dict) -> str:
        await self.release.wait()
        return "done"

    async def open(self) -> Call:
        self.kit.register_channel(self.channel)

        @self.kit.on("voice_session_ended")
        async def ended(event: FrameworkEvent) -> None:
            self.ended.append(event)

        await self.kit.create_room(room_id="room")
        await self.kit.attach_channel("room", "voice")
        self.session = await self.channel.start_session("room", "caller", None)
        return self

    @property
    def open_sessions(self) -> int:
        return len(self.channel.get_room_sessions("room"))

    def reason(self) -> str | None:
        assert self.open_sessions == 0
        assert len(self.ended) == 1
        return self.ended[0].data.get("reason")


async def test_a_session_ends_once_nobody_has_spoken_for_the_delay(clock):
    call = await Call(SessionEnding(silence_seconds=15)).open()
    await clock.passes(14.9)
    assert call.open_sessions == 1
    await clock.passes(0.1)
    assert call.reason() == "silence"
    assert call.session.end_reason is SessionEndReason.SILENCE
    assert call.session.state is VoiceSessionState.ENDED


async def test_a_channel_given_nothing_ends_no_session(clock):
    for ending in (None, SessionEnding()):
        call = await Call(ending).open()
        await clock.passes(3600)
        assert call.open_sessions == 1
        await call.channel.end_session(call.session)
        assert call.reason() is None
        assert call.session.end_reason is None


async def test_each_side_s_words_restart_the_delay(clock):
    call = await Call(SessionEnding(silence_seconds=15)).open()
    for role, final in (("user", False), ("assistant", False), ("user", True)):
        await clock.passes(10)
        await call.provider.simulate_transcription(call.session, "encore", role, final)
    await clock.passes(14)
    assert call.open_sessions == 1
    await clock.passes(1)
    assert call.reason() == "silence"


async def test_silence_is_counted_from_the_end_of_the_voice_played(clock):
    # A provider sends its audio faster than it is played.
    call = await Call(SessionEnding(silence_seconds=15)).open()
    await call.provider.simulate_response_start(call.session)
    for _ in range(20):
        await call.provider.simulate_audio(call.session, SECOND)
    await call.provider.simulate_response_end(call.session)
    await clock.passes(34)
    assert call.open_sessions == 1
    await clock.passes(1)
    assert call.reason() == "silence"


async def test_a_voice_cut_by_the_caller_is_not_waited_for(clock):
    call = await Call(SessionEnding(silence_seconds=15)).open()
    await call.provider.simulate_response_start(call.session)
    for _ in range(60):
        await call.provider.simulate_audio(call.session, SECOND)
    await call.provider.simulate_response_end(call.session)
    await clock.passes(2)
    await call.provider.simulate_speech_start(call.session)
    await call.provider.simulate_speech_end(call.session)
    await clock.passes(15)
    assert call.reason() == "silence"


async def test_the_silence_a_full_duplex_model_sends_holds_nothing(clock):
    call = await Call(SessionEnding(silence_seconds=15), full_duplex=True).open()
    for _ in range(15):
        await call.provider.simulate_audio(call.session, bytes(len(SECOND)))
        await clock.passes(1)
    assert call.reason() == "silence"


async def test_a_tool_at_work_holds_the_session_and_its_end_restarts_the_delay(clock):
    call = await Call(SessionEnding(silence_seconds=15, unanswered_seconds=20)).open()
    work = asyncio.create_task(
        call.provider.simulate_tool_call(call.session, "call-1", "look", {})
    )
    await clock.passes(100)
    assert call.open_sessions == 1
    call.release.set()
    await work
    await settle()
    await clock.passes(14)
    assert call.open_sessions == 1
    # The model does not comment the result: that is no work.
    await clock.passes(1)
    assert call.reason() == "silence"


async def test_a_task_delegated_from_the_room_holds_the_session(clock):
    call = await Call(SessionEnding(silence_seconds=15)).open()
    call.kit._room_tasks.start("task-1", "room", "tool")
    call.kit._room_tasks.start("task-2", "another room", "tool")
    await clock.passes(103.5)
    assert call.open_sessions == 1
    call.kit._room_tasks.end("task-1", "completed")
    await clock.passes(15)  # the whole delay, though nobody reports the task's end
    assert call.open_sessions == 1
    await clock.passes(1)
    assert call.reason() == "silence"


async def test_a_caller_who_speaks_at_length_is_not_cut_by_silence(clock):
    call = await Call(SessionEnding(silence_seconds=15)).open()
    await call.provider.simulate_speech_start(call.session)
    await clock.passes(100)
    assert call.open_sessions == 1
    await call.provider.simulate_speech_end(call.session)
    await clock.passes(15)
    assert call.reason() == "silence"


async def test_speech_the_assistant_does_not_answer_holds_a_session_for_its_own_delay(clock):
    call = await Call(
        SessionEnding(silence_seconds=15, unanswered_seconds=30), full_duplex=True
    ).open()
    for _ in range(29):  # a song
        await call.provider.simulate_transcription(call.session, "la la la", "user", False)
        await clock.passes(1)
    assert call.open_sessions == 1
    await clock.passes(1)
    assert call.reason() == "unanswered"


async def test_a_paused_session_is_silent_without_ending(clock):
    call = await Call(SessionEnding(silence_seconds=15)).open()
    await clock.passes(5)
    call.session.state = VoiceSessionState.PAUSED
    await clock.passes(9)
    call.session.state = VoiceSessionState.ACTIVE
    await clock.passes(14)
    assert call.open_sessions == 1
    call.session.state = VoiceSessionState.PAUSED
    await clock.passes(603.5)
    call.session.state = VoiceSessionState.ACTIVE
    await clock.passes(15)
    assert call.open_sessions == 1
    await clock.passes(1)
    assert call.reason() == "silence"


async def test_a_session_ends_at_its_longest_duration_whatever_happens(clock):
    call = await Call(SessionEnding(silence_seconds=15, max_duration_seconds=60)).open()
    closed = asyncio.Event()
    disconnect = call.provider.disconnect

    async def slow_disconnect(session: VoiceSession) -> None:
        await closed.wait()  # the network is slow to close
        await disconnect(session)

    call.provider.disconnect = slow_disconnect  # type: ignore[method-assign]
    for _ in range(59):
        await call.provider.simulate_transcription(call.session, "encore", "assistant", False)
        await clock.passes(1)
    assert call.open_sessions == 1
    await call.provider.simulate_speech_start(call.session)
    await clock.passes(1)
    # Hung up while it ends (a tool of the model): its end goes on.
    await call.channel.hang_up(call.session)
    closed.set()
    await clock.passes(1)
    assert call.reason() == "max_duration"


async def test_hanging_up_lets_the_goodbye_finish(clock):
    call = await Call(None).open()
    await call.channel.hang_up(call.session)
    await call.channel.hang_up(call.session)  # a model may call its tool twice
    assert call.open_sessions == 1
    await clock.passes(0.5)
    await call.provider.simulate_response_start(call.session)
    await call.provider.simulate_audio(call.session, SECOND * 2)
    await call.provider.simulate_response_end(call.session)
    await clock.passes(1.9)
    assert call.open_sessions == 1
    await clock.passes(0.2)
    assert call.reason() == "hang_up"


async def test_a_silence_does_not_cut_the_goodbye(clock):
    call = await Call(SessionEnding(silence_seconds=1, max_duration_seconds=2)).open()
    work = asyncio.create_task(
        call.provider.simulate_tool_call(call.session, "call-1", "look", {})
    )
    await settle()
    await call.channel.hang_up(call.session)
    call.release.set()
    await work
    await clock.passes(2.5)  # the model is slow to answer its tool's result
    assert call.open_sessions == 1
    await call.provider.simulate_response_start(call.session)
    await call.provider.simulate_audio(call.session, SECOND)
    await call.provider.simulate_response_end(call.session)
    await clock.passes(1.1)
    assert call.reason() == "hang_up"


async def test_hanging_up_waits_for_no_goodbye_already_said(clock):
    call = await Call(None).open()
    await call.channel.hang_up(call.session)
    await clock.passes(1.1)
    assert call.reason() == "hang_up"


async def test_hanging_up_never_outlasts_its_bound(clock):
    call = await Call(None).open()
    await call.provider.simulate_response_start(call.session)
    await call.provider.simulate_audio(call.session, SECOND * 60)
    await call.channel.hang_up(call.session, within=3)
    await clock.passes(2.9)
    assert call.open_sessions == 1
    await clock.passes(0.1)
    assert call.reason() == "hang_up"


async def test_a_caller_who_speaks_over_the_goodbye_ends_it(clock):
    call = await Call(None, full_duplex=True).open()
    await call.provider.simulate_audio(call.session, SECOND * 4)
    await call.channel.hang_up(call.session)
    # The words that asked for the end, transcribed late.
    await call.provider.simulate_transcription(call.session, "au revoir", "user", True)
    await clock.passes(2)
    assert call.open_sessions == 1
    await call.provider.simulate_transcription(call.session, "salut", "user", False)
    await clock.passes(0.1)
    assert call.reason() == "hang_up"


async def test_a_session_ended_by_someone_else_is_left_alone(clock):
    call = await Call(SessionEnding(silence_seconds=15)).open()
    await call.channel.hang_up(call.session)
    await call.channel.end_session(call.session)
    await clock.passes(60)
    assert call.reason() is None
    # Nobody follows it any more: it is ended as before.
    await call.channel.hang_up(call.session)
    assert len(call.ended) == 1


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
@pytest.mark.parametrize("name", ["silence_seconds", "unanswered_seconds", "max_duration_seconds"])
def test_a_delay_is_positive_and_finite(name, value):
    with pytest.raises(ValueError, match=name):
        SessionEnding(**{name: value})


# -- VoiceChannel --------------------------------------------------------------


async def voice_call(
    ending: SessionEnding | None,
    *,
    people: int = 1,
    backend: VoiceBackend | None = None,
    **options,
):
    backend = backend or MockVoiceBackend()
    stt, tts = MockSTTProvider(), MockTTSProvider()
    channel = VoiceChannel(
        "voice", stt=stt, tts=tts, backend=backend, session_ending=ending, **options
    )
    kit = RoomKit(stt=stt, tts=tts, voice=backend)
    kit.register_channel(channel)
    ended: list[FrameworkEvent] = []

    @kit.on("voice_session_ended")
    async def on_ended(event: FrameworkEvent) -> None:
        ended.append(event)

    await kit.create_room(room_id="room")
    await kit.attach_channel("room", "voice")
    sessions = [
        await kit.join("room", "voice", participant_id=f"person-{n}") for n in range(people)
    ]
    await settle()
    return kit, channel, sessions, ended


# Each backend's live session is ACTIVE, so its silence counts (RFC §12.2).
@pytest.mark.parametrize("backend", [MockVoiceBackend, TwilioWebSocketBackend])
async def test_a_voice_channel_ends_a_silent_session(clock, backend):
    kit, channel, [session], ended = await voice_call(
        SessionEnding(silence_seconds=15), backend=backend()
    )
    await clock.passes(10)
    channel._note_turn_speech(session.id, speaking=True)
    await clock.passes(60)
    channel._note_turn_speech(session.id, speaking=False)
    await clock.passes(5)
    # Bound again (its binding refreshed), the session is followed as before.
    channel.bind_session(session, "room", await kit.get_binding("room", "voice"))
    await clock.passes(9)
    assert ended == []
    await clock.passes(1)
    assert [event.data["reason"] for event in ended] == ["silence"]
    assert session.end_reason is SessionEndReason.SILENCE


async def test_a_turn_under_way_holds_a_voice_session(clock):
    kit, channel, [session], ended = await voice_call(SessionEnding(silence_seconds=15))
    answer = asyncio.Event()

    @kit.hook("before_broadcast")
    async def thinking(event, context):
        await answer.wait()
        from roomkit import HookResult

        return HookResult.allow()

    turn = asyncio.create_task(channel._route_text(session, "une question", "room"))
    await clock.passes(100)
    assert ended == []
    answer.set()
    await turn
    await clock.passes(14)
    assert ended == []
    await clock.passes(1)
    assert [event.data["reason"] for event in ended] == ["silence"]


async def test_a_voice_session_is_held_and_ended_in_the_room_it_went_to(clock):
    kit, _, [session], ended = await voice_call(SessionEnding(silence_seconds=15))
    await kit.create_room(room_id="next")
    await kit.attach_channel("next", "voice")
    await kit.join("next", "voice", session=session)
    kit._room_tasks.start("task-1", "next", "tool")
    kit._room_tasks.start("task-2", "room", "tool")
    await clock.passes(100)
    assert ended == []
    kit._room_tasks.end("task-1", "completed")
    await clock.passes(16)
    assert [(event.room_id, event.data["reason"]) for event in ended] == [("next", "silence")]


async def test_hanging_up_a_voice_session_lets_the_voice_finish(clock):
    _, channel, [session], ended = await voice_call(None)
    playing = asyncio.Event()

    async def play(session: VoiceSession, audio: AsyncIterator[AudioChunk] | bytes) -> None:
        await playing.wait()

    channel._backend.send_audio = play  # type: ignore[method-assign]
    saying = asyncio.create_task(channel.say(session, "Au revoir."))
    await settle()
    await channel.hang_up(session, within=30)
    await clock.passes(4)
    assert ended == []
    playing.set()
    await saying
    await clock.passes(10)
    assert [event.data["reason"] for event in ended] == ["hang_up"]


async def test_a_closed_voice_channel_ends_no_session_any_more(clock):
    kit, channel, [session], _ = await voice_call(SessionEnding(max_duration_seconds=60))
    await kit.close()
    await clock.passes(61)
    assert session.end_reason is None
    await channel.hang_up(session)
    await clock.passes(6)
    assert session.end_reason is None


async def test_people_bridged_together_keep_each_other_s_session(clock):
    _, channel, [one, two], ended = await voice_call(
        SessionEnding(silence_seconds=15, unanswered_seconds=15),
        people=2,
        bridge=AudioBridgeConfig(),
    )
    for _ in range(6):  # one talks, two listens
        channel._note_turn_speech(one.id, speaking=True)
        channel._note_turn_speech(one.id, speaking=False)
        await clock.passes(10)
    assert ended == []
    await clock.passes(5)
    assert sorted(e.data["participant_id"] for e in ended) == ["person-0", "person-1"]
