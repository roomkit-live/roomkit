"""Wire state for one QwenCloud Audio Live WebSocket."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from roomkit._text import bounded_text, one_line
from roomkit.providers.ai.tool_calls import realtime_call_arguments
from roomkit.providers.openai.live_events import TurnGrouper
from roomkit.voice.base import VoiceSession, VoiceSessionState
from roomkit.voice.realtime.provider import _RealtimeSessionRejectedError
from roomkit.voice.utils import pcm16_has_activity

if TYPE_CHECKING:
    from websockets.asyncio.client import ClientConnection

    from roomkit.voice.realtime.qwen import QwenLiveProvider


def _display_field(value: object, limit: int) -> str:
    """Render a remote diagnostic field on one terminal line."""
    if not isinstance(value, str | int):
        return ""
    return bounded_text("".join(c for c in one_line(value) if c.isprintable()), limit)


def _setup_refusal(event: dict[str, Any]) -> _RealtimeSessionRejectedError:
    payload = event.get("error")
    error = payload if isinstance(payload, dict) else {}
    details = error.get("details")
    details = details if isinstance(details, dict) else {}
    reason = error.get("message") or event.get("reason") or payload
    diagnostic = reason.casefold() if isinstance(reason, str) else ""
    if diagnostic.startswith("tts session.config failed") and "cuda out of memory" in diagnostic:
        summary = "QwenCloud could not start speech synthesis. Its server ran out of GPU memory."
    else:
        summary = "QwenCloud could not start the live session."
        if message := _display_field(reason, 200):
            summary += f" {message}"

    if code := _display_field(error.get("code"), 64):
        summary += f" Code: {code}."
    if request_id := _display_field(details.get("request_id"), 128):
        summary += f" Request ID: {request_id}"
    return _RealtimeSessionRejectedError(
        summary, provider="QwenCloud", retryable=details.get("retryable") is True, event=event
    )


class QwenSession:
    def __init__(
        self, provider: QwenLiveProvider, session: VoiceSession, ws: ClientConnection, gap: float
    ) -> None:
        self.provider = provider
        self.session = session
        self.ws = ws
        self.reader: asyncio.Task[None] | None = None
        self.closing = False
        self.closed = asyncio.Event()
        self.delegations: set[str] = set()
        self.frontend_tools = False
        self.reported_items: set[tuple[str, str]] = set()
        self.backend_model = ""
        self.user = TurnGrouper(gap, on_open=self._speech_start, on_close=self._speech_end)
        self.assistant = TurnGrouper(
            gap, on_open=self._response_start, on_close=self._response_end
        )

    async def send(self, kind: str, **fields: Any) -> None:
        await self.ws.send(json.dumps({"type": kind, "event_id": uuid4().hex, **fields}))

    async def start(self, settings: dict[str, Any]) -> None:
        self.frontend_tools = bool(settings.get("tools"))
        self.backend_model = settings["delegation"]["responses"]["model"]
        await self.send("session.update", session=settings)
        async with asyncio.timeout(12):
            while True:
                event = json.loads(await self.ws.recv())
                kind = event["type"]
                if kind in ("error", "session.closed"):
                    raise _setup_refusal(event)
                if kind in ("session.created", "session.updated"):
                    details = event["session"]
                    if details.get("id"):
                        self.session.provider_session_id = details["id"]
                    if kind == "session.updated":
                        return
                elif kind == "session.usage.updated":
                    self._usage(event)

    async def receive(self) -> None:
        reason = "Connection closed"
        try:
            async for data in self.ws:
                if self.provider._sessions.get(self.session.id) is not self:
                    # A disconnect from a callback this reader ran took the
                    # connection: what the socket still holds reaches no
                    # session (RMK-2541).
                    break
                event = json.loads(data)
                if event["type"] == "session.closed":
                    self._usage(event)
                    reason = event.get("reason", reason)
                    break
                await self._event(event)
        except Exception as exc:
            reason = str(exc)
        finally:
            self.closed.set()
            await self.user.close()
            await self.assistant.close()
            await self.provider._abandon_open_tool_calls(
                self.session, where=lambda state: state is self
            )
            if not self.closing:
                self.session.state = VoiceSessionState.ENDED
                self.provider._release(self)
                await self.ws.close()
                await self.provider._fire(
                    self.provider._error_callbacks, self.session, "qwen_session_closed", reason
                )

    async def close(self) -> None:
        from websockets.exceptions import ConnectionClosed

        if self.reader is asyncio.current_task():
            # A callback runs inside the reader and cannot read its own close acknowledgement.
            self.closing = True
            await self.ws.close()
            return
        if self.closing:
            await self.closed.wait()
            return
        self.closing = True
        try:
            async with asyncio.timeout(3):
                if not self.closed.is_set():
                    await self.send("session.close")
                    await self.closed.wait()
                await self.ws.close()
        except (TimeoutError, OSError, ConnectionClosed):
            # A congested media connection can block even session.close's send.
            self.ws.transport.abort()
        finally:
            if self.reader and self.reader is not asyncio.current_task():
                if not self.closed.is_set():
                    self.reader.cancel()
                await asyncio.gather(self.reader, return_exceptions=True)
            self.closed.set()

    async def _event(self, event: dict[str, Any]) -> None:
        kind = event["type"]
        p = self.provider
        if kind == "session.output_audio.delta":
            data = base64.b64decode(event["delta"], validate=True)
            if len(data) % 2:
                raise ValueError("Qwen returned an incomplete PCM16 sample")
            if pcm16_has_activity(data):
                await self.assistant.feed("")
            await p._fire(p._audio_callbacks, self.session, data)
        elif kind in ("session.input_transcript.delta", "session.output_transcript.delta"):
            role = "user" if kind == "session.input_transcript.delta" else "assistant"
            delta = event["delta"]
            if delta:
                turn = self.user if role == "user" else self.assistant
                await turn.feed(delta)
                await p._fire(p._transcription_callbacks, self.session, delta, role, False)
        elif kind == "session.delegation.created":
            delegation_id = event["delegation_id"]
            if delegation_id not in self.delegations:
                self.delegations.add(delegation_id)
                await p._fire(p._delegation_callbacks, self.session, delegation_id, "hosted")
        elif kind == "session.event" and self.frontend_tools:
            await self._frontend_item(event["event"], event.get("event_id"))
        elif kind == "response.event":
            if event["event"]["type"] == "delegation.completed":
                self.delegations.discard(event.get("delegation_id", ""))
            else:
                await self._backend(event["event"])
        elif kind == "session.usage.updated":
            self._usage(event)
        elif kind == "error":
            error = event["error"]
            await p._fire(p._error_callbacks, self.session, error["code"], error["message"])

    async def _backend(self, event: dict[str, Any]) -> None:
        response = event.get("response", {})
        kind = event["type"]
        if kind == "response.completed" and (usage := response.get("usage")):
            self.session._last_usage = {
                "backend": {**usage, "model": response.get("model") or self.backend_model}
            }
            self.provider._publish_usage(self.session)
        elif kind in ("response.failed", "response.incomplete"):
            await self.provider._fire(
                self.provider._error_callbacks,
                self.session,
                kind,
                str(response.get("error") or response.get("incomplete_details") or kind),
            )

    async def _frontend_item(self, event: dict[str, Any], event_id: str | None) -> None:
        item = event.get("item", {})
        if item.get("type") != "function_call" or not (
            event["type"] == "response.output_item.done" or item.get("status") == "completed"
        ):
            return
        call_id = item.get("call_id", "")
        if item_id := item.get("id"):
            key = ("item", item_id)
        elif event["type"] != "response.output_item.done":
            # Without item identity, only the terminal notification is unambiguous.
            return
        elif event_id:
            key = ("event", event_id)
        else:
            key = ("call", call_id)
        if key in self.reported_items:
            return
        self.reported_items.add(key)
        self.provider._book_tool_call(self.session, call_id, self)
        await self.provider._fire(
            self.provider._tool_call_callbacks,
            self.session,
            call_id,
            item.get("name", ""),
            realtime_call_arguments(item.get("arguments"), cut=item.get("status") == "incomplete"),
        )

    def _usage(self, event: dict[str, Any]) -> None:
        seconds = event.get("usage", {}).get("seconds")
        if isinstance(seconds, int | float):
            self.session._last_usage = {"live_seconds": seconds}
            self.provider._publish_usage(self.session)

    async def _speech_start(self) -> None:
        await self.provider._fire(self.provider._speech_start_callbacks, self.session)

    async def _response_start(self) -> None:
        await self.provider._fire(self.provider._response_start_callbacks, self.session)

    async def _speech_end(self, text: str) -> None:
        await self._final(text, "user")
        await self.provider._fire(self.provider._speech_end_callbacks, self.session)

    async def _response_end(self, text: str) -> None:
        await self._final(text, "assistant")
        await self.provider._fire(self.provider._response_end_callbacks, self.session)

    async def _final(self, text: str, role: str) -> None:
        if text.strip():
            await self.provider._fire(
                self.provider._transcription_callbacks, self.session, text, role, True
            )
