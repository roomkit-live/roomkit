"""Provider response lifecycle for RealtimeVoiceChannel."""

from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from roomkit.channels._realtime_host_hooks import fire_session_error
from roomkit.models.event import EventSource
from roomkit.telemetry.base import Attr, SpanKind
from roomkit.voice.base import VoiceSessionState

if TYPE_CHECKING:
    from roomkit.channels._session_ending import SessionEndings
    from roomkit.core.framework import RoomKit
    from roomkit.models.enums import ChannelType
    from roomkit.voice.backends.base import VoiceBackend
    from roomkit.voice.base import VoiceSession
    from roomkit.voice.realtime.provider import RealtimeVoiceProvider

logger = logging.getLogger("roomkit.channels.realtime_voice")


@runtime_checkable
class RealtimeResponseHost(Protocol):
    """Contract: capabilities a host class must provide for RealtimeResponseMixin.

    Attributes provided by the host's ``__init__``:
        _state_lock: Guards mutable per-session state from concurrent access.
        _session_rooms: Maps session IDs to room IDs.
        _session_resamplers: Per-session (inbound, outbound) resampler pairs.
        _resample_executor: Single-thread executor owning resampler state.
        _session_transport_output_rates: Negotiated transport sample rate per session.
        _output_sample_rate: Provider output sample rate.
        _audio_forward_count: Count of audio chunks forwarded per session.
        _turn_spans: Active telemetry turn span per session.
        _session_spans: Active telemetry session span per session.
        _provider_idle: Whether the provider is idle per session.
        _user_speaking: Whether the user is currently speaking per session.
        _provider: The realtime voice provider.
        _transport: The voice backend transport.
        _framework: The RoomKit framework instance (or None).
        channel_id: Channel identifier.
        _telemetry_provider: Telemetry provider for spans.

    Cross-mixin methods (implemented elsewhere in the MRO):
        _track_task: Schedule an async task with exception handling.
        _send_client_message: Send a JSON message to the client UI.
        _update_idle_event: Update the idle signaling event for a session.
        _set_idle: Mark a session as idle after response completes.
        _run_in_resample_executor: Run a resampler-state mutation off-loop.
    """

    _state_lock: threading.Lock
    _session_rooms: dict[str, str]
    _session_resamplers: dict[str, Any]
    _audio_send_queues: dict[str, asyncio.Queue[Any]]
    _resample_executor: ThreadPoolExecutor | None
    _session_transport_output_rates: dict[str, int]
    _output_sample_rate: int
    _audio_forward_count: dict[str, int]
    _audio_generation: dict[str, int]
    _response_generation: dict[str, int]
    _audio_drained: set[str]
    _turn_spans: dict[str, Any]
    _session_spans: dict[str, Any]
    _provider_idle: dict[str, bool]
    _user_speaking: dict[str, bool]
    _provider: RealtimeVoiceProvider
    _transport: VoiceBackend
    _framework: RoomKit | None
    channel_id: str
    channel_type: ChannelType
    _telemetry_provider: Any

    def _note_provider_output(self, session_id: str) -> None: ...

    def _track_task(self, loop: Any, coro: Any, *, name: str) -> Any: ...

    async def _send_client_message(self, session: Any, message: dict[str, Any]) -> None: ...

    def _update_idle_event(self, session_id: str) -> None: ...

    async def _set_idle(self, session: Any, response_generation: int) -> None: ...

    async def end_session(self, session: Any) -> None: ...

    async def _run_in_resample_executor(self, fn: Any, *args: Any) -> Any: ...


class RealtimeResponseMixin:
    """Response start/end, idle signaling, turn spans for RealtimeVoiceChannel.

    Host contract: :class:`RealtimeResponseHost`.
    """

    _state_lock: threading.Lock
    _session_rooms: dict[str, str]
    _session_resamplers: dict[str, Any]
    _audio_send_queues: dict[str, asyncio.Queue[Any]]
    _resample_executor: ThreadPoolExecutor | None
    _session_transport_output_rates: dict[str, int]
    _output_sample_rate: int
    _audio_forward_count: dict[str, int]
    _audio_generation: dict[str, int]
    _response_generation: dict[str, int]
    _audio_drained: set[str]
    _turn_spans: dict[str, Any]
    _session_spans: dict[str, Any]
    _provider_idle: dict[str, bool]
    _user_speaking: dict[str, bool]
    _provider: RealtimeVoiceProvider
    _endings: SessionEndings
    _transport: VoiceBackend
    _framework: RoomKit | None
    channel_id: str
    channel_type: ChannelType
    _telemetry_provider: Any

    _note_provider_output: Any
    _track_task: Any  # see RealtimeResponseHost — cross-mixin
    _send_client_message: Any  # see RealtimeResponseHost — cross-mixin
    _update_idle_event: Any  # see RealtimeResponseHost — cross-mixin
    _set_idle: Any  # see RealtimeResponseHost — cross-mixin
    _send_outbound_audio: Any  # see RealtimeAudioMixin
    end_session: Any  # see RealtimeResponseHost — host lifecycle
    _run_in_resample_executor: Any  # see RealtimeResponseHost — cross-mixin

    def _on_provider_response_start(self, session: VoiceSession) -> Any:
        """Handle AI response start — activate AEC, publish typing indicator."""
        self._endings.answered(session.id)
        self._note_provider_output(session.id)
        with self._state_lock:
            # AI is responding → user has stopped speaking.  Clear the flag
            # so _on_provider_audio stops dropping outbound audio.
            self._user_speaking[session.id] = False
            self._audio_forward_count[session.id] = 0
            self._response_generation[session.id] = (
                self._response_generation.get(session.id, 0) + 1
            )
            self._audio_drained.discard(session.id)
        self._provider_idle[session.id] = False
        self._update_idle_event(session.id)
        # Activate AEC: echo cancellation is bypassed until playback starts
        # to avoid the stale adaptive filter suppressing user speech.
        pipeline = getattr(self, "_pipeline", None)
        if pipeline is not None and pipeline._config.aec is not None:
            pipeline.set_aec_active(session.id, True)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._track_task(
            loop,
            self._handle_response_indicator(session, is_speaking=True),
            name=f"rt_response_start:{session.id}",
        )

    def _on_provider_response_end(self, session: VoiceSession) -> Any:
        """Handle AI response end — flush, signal, clear indicator.

        IMPORTANT: the flush + end_of_response travel through the same
        per-session send queue as the audio chunks, so the send worker
        delivers audio -> flush -> RESPONSE_END in queue order regardless
        of awaits inside the transport. When no queue exists (no audio
        was forwarded this turn), the flush runs as its own task.
        """
        self._endings.answered(session.id)
        with self._state_lock:
            resamplers = self._session_resamplers.get(session.id)
            transport_rate = self._session_transport_output_rates.get(session.id)
            send_queue = self._audio_send_queues.get(session.id)
            generation = self._audio_generation.get(session.id, 0)
            response_generation = self._response_generation.get(session.id, 0)
            forwarded = self._audio_forward_count.get(session.id, 0)
            self._provider_idle[session.id] = True

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if send_queue is not None:
            send_queue.put_nowait(
                ("eor", resamplers, transport_rate, generation, response_generation)
            )
        else:
            self._track_task(
                loop,
                self._flush_and_signal_end(
                    session, resamplers, transport_rate, generation, response_generation
                ),
                name=f"rt_signal_eor:{session.id}",
            )
        self._track_task(
            loop,
            self._handle_response_indicator(session, is_speaking=False, forwarded=forwarded),
            name=f"rt_response_end:{session.id}",
        )

    async def _flush_and_signal_end(
        self,
        session: VoiceSession,
        resamplers: tuple[Any, Any] | None,
        transport_rate: int | None,
        generation: int,
        response_generation: int,
    ) -> None:
        """Flush the outbound resampler's pending frame, then signal end.

        The flush condition mirrors the resample condition in
        ``_process_provider_audio`` exactly: when outbound chunks hop
        through the resample executor, so does the flush — keeping the
        end-of-response marker behind every in-flight frame. When outbound
        resampling is inactive the resampler holds no state and nothing
        hops, matching the chunk path again.
        """
        if self._audio_generation.get(session.id, 0) == generation:
            if resamplers and transport_rate and transport_rate != self._output_sample_rate:
                flushed = await self._run_in_resample_executor(
                    resamplers[1].flush, transport_rate, 1, 2, session.id
                )
                if flushed and flushed.data:
                    await self._send_outbound_audio(session, flushed.data, generation)
            if self._audio_generation.get(session.id, 0) == generation:
                self._transport.end_of_response(session)
        pipeline = getattr(self, "_pipeline", None)
        if pipeline is not None:
            # The next response does not continue this one.
            pipeline._end_outbound(session.id)
        if (
            not self._transport.supports_playback_callback
            and self._response_generation.get(session.id, 0) == response_generation
        ):
            self._audio_forward_count.pop(session.id, None)
            if pipeline is not None and pipeline._config.aec is not None:
                pipeline.set_aec_active(session.id, False)
        await self._set_idle(session, response_generation)

    async def _handle_response_indicator(
        self, session: VoiceSession, *, is_speaking: bool, forwarded: int = 0
    ) -> None:
        """Publish ephemeral speaking indicator for the AI."""
        telemetry = self._telemetry_provider
        if not is_speaking:
            with self._state_lock:
                turn_span_id = self._turn_spans.pop(session.id, None)
            if forwarded:
                logger.info(
                    "Response ended: forwarded %d audio chunks for session %s",
                    forwarded,
                    session.id,
                )
            if turn_span_id:
                turn_attrs: dict[str, Any] = {"audio_chunks_forwarded": forwarded}
                last_usage = session._last_usage
                if last_usage:
                    turn_attrs[Attr.LLM_INPUT_TOKENS] = last_usage.get("input_tokens", 0)
                    turn_attrs[Attr.LLM_OUTPUT_TOKENS] = last_usage.get("output_tokens", 0)
                telemetry.end_span(turn_span_id, attributes=turn_attrs)
            # The snapshot is the turn's: cleared at its end, whether a span
            # traced the turn or not (RFC §12.4.2).
            session._last_usage = {}
        elif is_speaking:
            with self._state_lock:
                parent = self._session_spans.get(session.id)
                room_id = self._session_rooms.get(session.id)
            turn_span_id = telemetry.start_span(
                SpanKind.REALTIME_TURN,
                "realtime_turn",
                parent_id=parent,
                attributes={Attr.REALTIME_PROVIDER: self._provider.name},
                room_id=room_id,
                session_id=session.id,
                channel_id=self.channel_id,
            )
            with self._state_lock:
                self._turn_spans[session.id] = turn_span_id
        try:
            await self._send_client_message(
                session,
                {
                    "type": "speaking",
                    "speaking": is_speaking,
                    "who": "assistant",
                },
            )

            if self._framework:
                with self._state_lock:
                    room_id = self._session_rooms.get(session.id)
                if room_id:
                    await self._framework.publish_typing(
                        room_id,
                        user_id="assistant",
                        is_typing=is_speaking,
                        data={"session_id": session.id, "source": "realtime_voice"},
                    )

        except Exception:
            logger.exception("Error publishing response indicator for session %s", session.id)

    def _on_provider_error(self, session: VoiceSession, code: str, message: str) -> Any:
        """Handle provider error."""
        logger.error(
            "Realtime provider error for session %s: [%s] %s",
            session.id,
            code,
            message,
        )
        self._announce_provider_error(session, code, message)
        # Providers also surface recoverable protocol errors and warnings via
        # this callback.  A fatal transport loss is distinguished without a
        # public callback-signature change: providers mark the shared session
        # ENDED before firing.  Tear the channel/transport down asynchronously
        # so provider receive loops never cancel or await themselves.
        if session.state != VoiceSessionState.ENDED:
            return None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None
        self._track_task(
            loop,
            self._end_failed_provider_session(session),
            name=f"rt_provider_failed:{session.id}",
        )
        return None

    def _announce_provider_error(self, session: VoiceSession, code: str, message: str) -> None:
        """Map the provider's ``on_error`` onto ON_ERROR (RFC §12.5).

        Every provider failure, not only the fatal ones: a rate limit or a
        rejected turn leaves the session alive and is precisely what a host
        wants to surface, while a log line reaches nobody watching the room.
        Scheduled rather than awaited — this runs inside a provider receive
        loop, which must not wait on hooks.
        """
        if self._framework is None or not session.room_id:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._track_task(
            loop,
            self._fire_session_error_hook(
                session,
                error=message,
                error_type=code,
                category="realtime_provider",
                provider=self._provider.name,
            ),
            name=f"rt_provider_error:{session.id}",
        )

    async def _fire_session_error_hook(
        self, session: VoiceSession, *, error: str, error_type: str, category: str, provider: str
    ) -> None:
        """Fire ON_ERROR for a failure of *session*'s, as its channel: the
        provider's, or the reasoning backend's turn (RFC §12.4.1)."""
        source = EventSource(
            channel_id=self.channel_id,
            channel_type=self.channel_type,
            participant_id=session.participant_id,
            provider=provider,
        )
        await fire_session_error(
            self._framework,
            source,
            session,
            error=error,
            error_type=error_type,
            category=category,
        )

    async def _end_failed_provider_session(self, session: VoiceSession) -> None:
        """Release channel and transport state after a fatal provider loss.

        The provider ended the session and freed its id before telling the
        channel. The teardown waits one loop turn, for the provider's own
        retirement, and never for the error callbacks: a session a callback
        told of the loss connects again (``renegotiate()``, then the
        provider's ``connect()``) before awaiting anything is kept, with its
        transport (RMK-2499); one connected again later is ended all the
        same, its transport closed, and its new provider connection serves
        no one (RMK-2519). A participant who comes back is a new session
        (RFC §12.2)."""
        # Yield once so the provider can finish its own map/socket retirement.
        await asyncio.sleep(0)
        if session.state != VoiceSessionState.ENDED:
            # A callback told of the loss connected the session again under
            # its id: the connection is a new one, not this loss's to end
            # (RMK-2499).
            return
        with self._state_lock:
            active = session.id in getattr(self, "_sessions", {})
        if active:
            await self.end_session(session)
