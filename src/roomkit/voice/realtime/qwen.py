"""Qwen Audio Live full-duplex speech, frontend tools and hosted reasoning."""

from __future__ import annotations

import asyncio
import base64
import json
import math
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import uuid4

from roomkit.providers._url_refusal import masking_url_refusal_async
from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.openai.live_events import format_backend_tools
from roomkit.voice.base import VoiceSession, VoiceSessionState
from roomkit.voice.realtime._qwen_session import QwenSession
from roomkit.voice.realtime.injection import VoiceInjectionResult
from roomkit.voice.realtime.provider import RealtimeVoiceProvider, placed_intent
from roomkit.voice.voices import VoiceInfo

_FRONTEND = "qwen-audio-4.0-realtime-preview"


@dataclass(frozen=True)
class QwenLiveConfig:
    """Connect to a regional QwenCloud endpoint with a hosted reasoning model."""

    api_key: str = field(repr=False)
    region: Literal["ap-southeast-1", "cn-beijing"] = "ap-southeast-1"
    backend_model: str = "qwen4-max"
    backend_instructions: str | None = None
    frontend_tools: bool = False
    turn_gap_s: float = 0.8

    def __post_init__(self) -> None:
        if not self.api_key.strip() or not math.isfinite(self.turn_gap_s) or self.turn_gap_s <= 0:
            raise ValueError("Qwen Live requires an API key and a positive turn gap")
        if self.region not in {"ap-southeast-1", "cn-beijing"}:
            raise ValueError("Unsupported Qwen Audio Live region")
        if not self.backend_model or not self.backend_model.strip():
            raise ValueError("Qwen Live requires a hosted reasoning model")


class QwenLiveProvider(RealtimeVoiceProvider):
    """Full-duplex PCM voice with Qwen-hosted reasoning.

    Enable frontend_tools to let the voice model call the channel's tools
    through its execution gate. Non-silent user text opens a native typed turn.
    """

    def __init__(self, config: QwenLiveConfig) -> None:
        super().__init__()
        self._config = config
        self._sessions: dict[str, QwenSession] = {}
        # Each connect under way, by session id: its session, its task.
        self._connecting: dict[str, tuple[VoiceSession, asyncio.Task[QwenSession]]] = {}

    @property
    def name(self) -> str:
        return "QwenLive"

    @property
    def model_name(self) -> str:
        return _FRONTEND

    @property
    def full_duplex(self) -> bool:
        return True

    @property
    def supports_mid_session_reconfigure(self) -> bool:
        return False

    @property
    def supports_tools(self) -> bool:
        return self._config.frontend_tools

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        return [ModelInfo(id=_FRONTEND, display_name="Qwen Audio 4.0 Realtime Preview")]

    @classmethod
    def available_voices(cls) -> list[VoiceInfo]:
        return [
            VoiceInfo(id=name)
            for name in (
                "yunshu",
                "xiaoman",
                "wanfeng",
                "qingyou",
                "poxiao",
                "maiya",
                "wulong",
                "xuesong",
            )
        ]

    def _settings(
        self, prompt: str | None, voice: str | None, tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        backend: dict[str, Any] = {"model": self._config.backend_model}
        if self._config.backend_instructions:
            backend["instructions"] = self._config.backend_instructions
        settings: dict[str, Any] = {
            "model": _FRONTEND,
            "turn_detection": {"type": "duplex"},
            "modalities": ["text", "audio"],
            "delegation": {"type": "responses", "responses": backend},
        }
        if tools and self._config.frontend_tools:
            settings["tools"] = format_backend_tools(tools)
        elif tools:
            raise ValueError("Application tools on hosted Qwen Live require frontend_tools=True")
        if prompt is not None:
            settings["instructions"] = prompt
        if voice:
            settings["voice"] = voice
        return settings

    async def connect(
        self,
        session: VoiceSession,
        *,
        system_prompt: str | None = None,
        voice: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        input_sample_rate: int = 16000,
        output_sample_rate: int = 24000,
        server_vad: bool = True,
        provider_config: dict[str, Any] | None = None,
    ) -> None:
        if (input_sample_rate, output_sample_rate) != (16000, 24000) or not server_vad:
            raise ValueError("Qwen Live requires 16 kHz input, 24 kHz output and server VAD")
        if temperature is not None or provider_config:
            raise ValueError("Unsupported Qwen Live session settings")
        if session.state == VoiceSessionState.ENDED:
            raise ValueError("Cannot connect an ended session")
        self._refuse_session_id_in_use(
            session, held=session.id in self._sessions or session.id in self._connecting
        )
        settings = self._settings(system_prompt, voice, tools or [])
        task = asyncio.create_task(
            self._open(session, settings), name=f"qwen_connect:{session.id}"
        )
        self._connecting[session.id] = (session, task)
        try:
            state = await task
        except asyncio.CancelledError:
            # A caller can be cancelled after the handshake finished and before
            # it took ownership of the connection.
            if task.done() and not task.cancelled() and task.exception() is None:
                await task.result().ws.close()
            raise
        finally:
            if self._connecting.get(session.id, (None, None))[1] is task:
                self._connecting.pop(session.id)
        self._sessions[session.id] = state
        session.state = VoiceSessionState.ACTIVE
        state.reader = self._session_task(state.receive(), name=f"qwen_live:{session.id}")

    async def _open(self, session: VoiceSession, settings: dict[str, Any]) -> QwenSession:
        try:
            from websockets.asyncio.client import connect
        except ImportError as exc:
            raise ImportError(
                "Install Qwen Live dependencies with: pip install roomkit[websocket]"
            ) from exc

        ws = await masking_url_refusal_async(
            lambda: connect(
                f"wss://{self._config.region}.maas.qwencloudapi.com/api-ws/v1/live"
                "?model=qwen-audio-3.1-live",
                additional_headers={"Authorization": f"Bearer {self._config.api_key}"},
                open_timeout=10,
                close_timeout=1,
            )
        )
        try:
            state = QwenSession(self, session, ws, self._config.turn_gap_s)
            await state.start(settings)
        except BaseException:
            await ws.close()
            raise
        return state

    def _release(self, state: QwenSession) -> None:
        if self._sessions.get(state.session.id) is state:
            self._sessions.pop(state.session.id)

    def is_responding(self, session_id: str) -> bool:
        state = self._sessions.get(session_id)
        return bool(state and state.assistant.open)

    def _state_of(self, session: VoiceSession) -> QwenSession | None:
        """*session*'s connection; ``None`` when it has none, or when its id
        is another session's now: a call on a session whose connection is
        gone reaches no other (RMK-2521)."""
        state = self._sessions.get(session.id)
        if state is None or state.session is not session:
            return None
        return state

    async def send_audio(self, session: VoiceSession, audio: bytes) -> None:
        if len(audio) % 2:
            raise ValueError("Incomplete PCM16 sample")
        state = self._state_of(session)
        if state and audio and not state.closing:
            await state.send("session.input_audio.append", audio=base64.b64encode(audio).decode())

    async def inject_text(
        self, session: VoiceSession, text: str, *, role: str = "user", silent: bool = False
    ) -> VoiceInjectionResult:
        """A non-silent user turn gets an answer. Other intents need context append support."""
        role = placed_intent(self, role)  # An event's place (RFC §12.4).
        if role != "user" or silent:
            return VoiceInjectionResult(
                status="not_sent", reason="qwen_live_injection_unsupported"
            )
        state = self._state_of(session)
        if state is None or state.closing or state.closed.is_set():
            return VoiceInjectionResult(status="not_sent", reason="qwen_session_unavailable")
        await state.send(
            "session.item.create",
            item={
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            },
        )
        return VoiceInjectionResult(status="sent")

    async def submit_tool_result(self, session: VoiceSession, call_id: str, result: str) -> None:
        if self._state_of(session) is None:
            # Its calls, if any, are a newer session's under the id (RMK-2521).
            self._log_dropped_result(session, call_id)
            return
        held, booked = self._answerable_tool_call(session, call_id)
        if held and self._sessions.get(session.id) is booked and not booked.closing:
            await booked.send(
                "session.item.create",
                item={"type": "function_call_output", "call_id": call_id, "output": result},
            )

    async def interrupt(self, session: VoiceSession) -> None:
        """The duplex model handles overlapping speech itself."""

    async def send_event(self, session: VoiceSession, event: dict[str, Any]) -> None:
        state = self._state_of(session)
        if state is None:
            raise RuntimeError("Qwen Live session is not connected")
        await state.ws.send(json.dumps({"event_id": uuid4().hex, **event}))

    async def disconnect(self, session: VoiceSession) -> None:
        # A disconnect acts on the connection of the session it is handed
        # only: the id may be a newer session's now (RMK-2510).
        connecting, task = self._connecting.get(session.id, (None, None))
        if connecting is session and task is not None and task is not asyncio.current_task():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        state = self._sessions.get(session.id)
        if state is not None and state.session is session:
            await state.close()
            self._release(state)
        session.state = VoiceSessionState.ENDED

    async def close(self) -> None:
        tasks = [task for _, task in self._connecting.values()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        others = []
        for state in list(self._sessions.values()):
            if state.reader is asyncio.current_task():
                await self.disconnect(state.session)
            else:
                others.append(state.session)
        await asyncio.gather(*(self.disconnect(session) for session in others))
