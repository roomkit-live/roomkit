"""A full-duplex provider leaves interruption to the model (RFC §12.4.1).

GPT-Live listens and speaks at once and handles being talked over itself. On
such a session the channel must not run its barge-in path — no playback flush,
no provider interrupt or truncation, no gating of provider audio on user
speech — while the observation side of speech (hooks, client indicator) keeps
working. The channel also announces every reasoning delegation to
ON_REALTIME_DELEGATION, whichever backend it went to.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from unittest.mock import MagicMock

import pytest

from roomkit import HookExecution, HookTrigger, RoomKit
from roomkit.channels.realtime_voice import RealtimeVoiceChannel
from roomkit.voice.base import VoiceSession, VoiceSessionState
from roomkit.voice.events import VADAudioLevelEvent, VADSilenceEvent
from roomkit.voice.pipeline.config import AudioPipelineConfig
from roomkit.voice.pipeline.vad.base import VADEvent, VADEventType
from roomkit.voice.pipeline.vad.mock import MockVADProvider
from roomkit.voice.realtime.events import RealtimeDelegationEvent
from roomkit.voice.realtime.mock import MockRealtimeProvider, MockRealtimeTransport
from roomkit.voice.realtime.provider import RealtimeVoiceProvider

AUDIO = b"\x01\x00" * 480  # 20 ms of PCM16 at 24 kHz


async def _session(
    provider: MockRealtimeProvider, *, pipeline: AudioPipelineConfig | None = None
) -> tuple[RoomKit, RealtimeVoiceChannel, MockRealtimeTransport, VoiceSession]:
    transport = MockRealtimeTransport()
    channel = RealtimeVoiceChannel(
        "rt-1",
        provider=provider,
        transport=transport,
        input_sample_rate=24000,
        output_sample_rate=24000,
        pipeline=pipeline,
    )
    kit = RoomKit()
    kit.register_channel(channel)
    await kit.create_room(room_id="r1")
    await kit.attach_channel("r1", "rt-1")
    session = await channel.start_session("r1", "user-1", "fake-ws")
    return kit, channel, transport, session


async def _until(ready: Callable[[], bool]) -> None:
    async with asyncio.timeout(2):
        while not ready():
            await asyncio.sleep(0.005)


def _prime_playback(channel: RealtimeVoiceChannel, session: VoiceSession) -> None:
    """Make the session look mid-response, so a barge-in would have work to do."""
    channel._provider_idle[session.id] = False  # noqa: SLF001
    channel._playback_started_at[session.id] = 1.0  # noqa: SLF001
    channel._playback_position_ms[session.id] = 320.0  # noqa: SLF001


class TestProviderContract:
    def test_half_duplex_is_the_default(self) -> None:
        assert MockRealtimeProvider().full_duplex is False
        assert MockRealtimeProvider(full_duplex=True).full_duplex is True

    async def test_base_provider_has_no_delegation_output(self) -> None:
        """A provider that never delegates has nothing to answer with."""
        provider = MockRealtimeProvider()
        session = VoiceSession(
            id="s1",
            room_id="r1",
            participant_id="u1",
            channel_id="rt-1",
            state=VoiceSessionState.ACTIVE,
        )
        with pytest.raises(NotImplementedError, match="reasoning delegation"):
            await RealtimeVoiceProvider.submit_delegation_output(
                provider, session, "d1", "text", spoken=True
            )

    async def test_cancellation_callbacks_register_on_the_base_and_fire_only_when_told(
        self,
    ) -> None:
        """A provider without the wire event never fires it; one with it fires the list."""

        class _Bare(RealtimeVoiceProvider):
            @property
            def name(self) -> str:
                return "bare"

            async def connect(self, *a, **k):  # noqa: ANN002, ANN003, ANN202
                return None

            async def send_audio(self, *a, **k):  # noqa: ANN002, ANN003, ANN202
                return None

            async def inject_text(self, *a, **k):  # noqa: ANN002, ANN003, ANN202
                return None

            async def submit_tool_result(self, *a, **k):  # noqa: ANN002, ANN003, ANN202
                return None

            async def interrupt(self, *a, **k):  # noqa: ANN002, ANN003, ANN202
                return None

            async def disconnect(self, *a, **k):  # noqa: ANN002, ANN003, ANN202
                return None

            async def close(self) -> None:
                return None

        provider = _Bare()
        told: list[list[str]] = []
        provider.on_tool_call_cancelled(lambda _s, ids: told.append(ids))
        assert len(provider._tool_call_cancelled_callbacks) == 1
        assert told == []

        session = VoiceSession(id="s1", room_id="r1", participant_id="u1", channel_id="rt-1")
        await provider._fire(provider._tool_call_cancelled_callbacks, session, ["c1"])
        assert told == [["c1"]]


class TestInterruptionBelongsToTheModel:
    async def test_provider_audio_keeps_flowing_while_the_user_speaks(self) -> None:
        provider = MockRealtimeProvider(full_duplex=True)
        _, channel, transport, session = await _session(provider)
        await provider.simulate_response_start(session)
        await provider.simulate_speech_start(session)

        await provider.simulate_audio(session, AUDIO)
        await _until(lambda: bool(transport.sent_audio))  # full-duplex audio is not gated

        assert channel._user_speaking.get(session.id) is not True  # noqa: SLF001

    async def test_half_duplex_still_drops_audio_during_barge_in(self) -> None:
        """Regression guard: the existing barge-in path is untouched."""
        provider = MockRealtimeProvider()
        _, _, transport, session = await _session(provider)
        await provider.simulate_response_start(session)
        await provider.simulate_speech_start(session)

        await provider.simulate_audio(session, AUDIO)
        # Audio let through reaches the transport within a millisecond.
        await asyncio.sleep(0.05)

        assert transport.sent_audio == []

    async def test_provider_speech_start_flushes_nothing(self) -> None:
        provider = MockRealtimeProvider(full_duplex=True)
        _, channel, transport, session = await _session(provider)
        transport.interrupt = MagicMock()  # type: ignore[method-assign]
        _prime_playback(channel, session)

        await provider.simulate_speech_start(session)
        await asyncio.sleep(0.05)

        transport.interrupt.assert_not_called()
        assert not [c for c in provider.calls if c.method in {"interrupt", "truncate_audio"}]
        assert not [m for _, m in transport.sent_messages if m.get("type") == "clear_audio"]

    async def test_speech_hooks_fire_and_barge_in_does_not(self) -> None:
        provider = MockRealtimeProvider(full_duplex=True)
        kit, channel, _, session = await _session(provider)
        _prime_playback(channel, session)
        seen: list[str] = []

        @kit.hook(HookTrigger.ON_SPEECH_START, HookExecution.ASYNC)
        async def on_start(event, ctx) -> None:  # noqa: ANN001
            seen.append("start")

        @kit.hook(HookTrigger.ON_SPEECH_END, HookExecution.ASYNC)
        async def on_end(event, ctx) -> None:  # noqa: ANN001
            seen.append("end")

        @kit.hook(HookTrigger.ON_BARGE_IN, HookExecution.ASYNC)
        async def on_barge_in(event, ctx) -> None:  # noqa: ANN001
            seen.append("barge_in")

        await provider.simulate_speech_start(session)
        await provider.simulate_speech_end(session)
        await _until(lambda: "end" in seen)  # a barge-in would be announced before it

        assert seen.count("start") == 1
        assert seen.count("end") == 1
        assert "barge_in" not in seen

    @pytest.mark.parametrize("ended", [False, True], ids=["live", "ended-while-waiting"])
    async def test_worker_vad_reports_silence_and_levels_without_interrupting(
        self, ended: bool
    ) -> None:
        """Each observation is reported in order, even when the session ends
        while it waits behind a suspended hook (RFC §9.3, RMK-2680)."""
        vad = MockVADProvider(
            events=[
                VADEvent(type=VADEventType.SILENCE, duration_ms=125.5),
                VADEvent(type=VADEventType.AUDIO_LEVEL, level_db=-30, confidence=0.8),
            ]
        )
        provider = MockRealtimeProvider(full_duplex=True)
        kit, channel, transport, session = await _session(
            provider, pipeline=AudioPipelineConfig(vad=vad, inbound_dsp_threads=1)
        )
        _prime_playback(channel, session)
        seen: list[tuple[str, int | float, bool]] = []
        entered = asyncio.Event()
        release = asyncio.Event()

        @kit.hook(HookTrigger.ON_VAD_SILENCE, HookExecution.ASYNC)
        async def on_silence(event: VADSilenceEvent, _ctx: object) -> None:
            entered.set()
            await release.wait()
            seen.append((event.session.id, event.silence_duration_ms, False))

        @kit.hook(HookTrigger.ON_VAD_AUDIO_LEVEL, HookExecution.ASYNC)
        async def on_level(event: VADAudioLevelEvent, _ctx: object) -> None:
            seen.append((event.session.id, event.level_db, event.is_speech))

        try:
            for _ in range(2):
                await transport.simulate_client_audio(session, AUDIO)
            # The worker schedules each VAD callback before forwarding the frame.
            await _until(lambda: entered.is_set() and len(provider.sent_audio) == 2)
            await asyncio.sleep(0)
            assert not seen
            if ended:
                await channel.end_session(session)
            release.set()
            await _until(lambda: len(seen) == 2)
            assert seen == [(session.id, 125, False), (session.id, -30.0, True)]
            assert not any(
                c.method
                in {"interrupt", "truncate_audio", "send_activity_start", "send_activity_end"}
                for c in provider.calls
            )
        finally:
            release.set()
            await kit.close()

    async def test_pipeline_vad_is_observation_only(self) -> None:
        provider = MockRealtimeProvider(full_duplex=True)
        kit, channel, transport, session = await _session(
            provider, pipeline=AudioPipelineConfig(vad=MockVADProvider())
        )
        transport.interrupt = MagicMock()  # type: ignore[method-assign]
        _prime_playback(channel, session)
        seen: list[str] = []

        @kit.hook(HookTrigger.ON_SPEECH_START, HookExecution.ASYNC)
        async def on_start(event, ctx) -> None:  # noqa: ANN001
            seen.append("start")

        @kit.hook(HookTrigger.ON_SPEECH_END, HookExecution.ASYNC)
        async def on_end(event, ctx) -> None:  # noqa: ANN001
            seen.append("end")

        @kit.hook(HookTrigger.ON_BARGE_IN, HookExecution.ASYNC)
        async def on_barge_in(event, ctx) -> None:  # noqa: ANN001
            seen.append("barge_in")

        channel._on_pipeline_speech_start(session)  # noqa: SLF001
        channel._on_pipeline_speech_end(session)  # noqa: SLF001
        await _until(lambda: "end" in seen)  # a barge-in would be announced before it

        assert seen == ["start", "end"]
        transport.interrupt.assert_not_called()
        methods = {c.method for c in provider.calls}
        assert not methods & {
            "interrupt",
            "truncate_audio",
            "send_activity_start",
            "send_activity_end",
        }
        connect = next(c for c in provider.calls if c.method == "connect")
        assert connect.args["server_vad"] is True

    async def test_half_duplex_pipeline_vad_still_signals_activity(self) -> None:
        """Regression guard: the manual-VAD contract for Gemini-style providers."""
        provider = MockRealtimeProvider()
        _, channel, _, session = await _session(
            provider, pipeline=AudioPipelineConfig(vad=MockVADProvider())
        )

        channel._on_pipeline_speech_start(session)  # noqa: SLF001
        channel._on_pipeline_speech_end(session)  # noqa: SLF001

        def methods() -> list[str]:
            return [c.method for c in provider.calls]

        await _until(lambda: {"send_activity_start", "send_activity_end"} <= set(methods()))
        connect = next(c for c in provider.calls if c.method == "connect")
        assert connect.args["server_vad"] is False


class TestDelegationHook:
    async def test_fires_for_both_targets(self) -> None:
        provider = MockRealtimeProvider(full_duplex=True)
        kit, _, _, session = await _session(provider)
        seen: list[RealtimeDelegationEvent] = []

        @kit.hook(HookTrigger.ON_REALTIME_DELEGATION, HookExecution.ASYNC)
        async def on_delegation(event, ctx) -> None:  # noqa: ANN001
            seen.append(event)

        await provider.simulate_delegation(session, "d-hosted", "hosted")
        await provider.simulate_delegation(session, "d-client", "integrator")
        await _until(lambda: len(seen) == 2)

        assert {(e.delegation_id, e.target) for e in seen} == {
            ("d-hosted", "hosted"),
            ("d-client", "integrator"),
        }
        assert all(e.session is session for e in seen)

    async def test_no_hook_registered_is_quiet(self) -> None:
        provider = MockRealtimeProvider(full_duplex=True)
        _, _, _, session = await _session(provider)

        await provider.simulate_delegation(session, "d1", "hosted")
        await asyncio.sleep(0.05)

    async def test_ended_session_is_ignored(self) -> None:
        provider = MockRealtimeProvider(full_duplex=True)
        kit, channel, _, session = await _session(provider)
        seen: list[RealtimeDelegationEvent] = []

        @kit.hook(HookTrigger.ON_REALTIME_DELEGATION, HookExecution.ASYNC)
        async def on_delegation(event, ctx) -> None:  # noqa: ANN001
            seen.append(event)

        await channel.end_session(session)
        await provider.simulate_delegation(session, "d1", "integrator")
        await asyncio.sleep(0.05)

        assert seen == []
