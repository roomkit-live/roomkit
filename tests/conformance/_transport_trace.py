"""A scripted transport's protocol traces (README, Calls: ``voice.trace``,
``realtime.trace``).

A voice channel bridges its transport's traces to its ``emit_trace``, and a
realtime voice channel its transport's, through ``set_trace_emitter`` (RFC
§15.6). A scripted transport keeps the emitter its channel last set, and emits
a trace at a protocol point through it, the record naming the session's channel
and id, as a transport does; one that holds no emitter emits nothing.
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping
from typing import Any

from roomkit.models import ProtocolTrace
from roomkit.voice import VoiceSession

TraceEmitter = Callable[[ProtocolTrace], Any]


def transport_trace(spec: Mapping[str, Any], session: VoiceSession) -> ProtocolTrace:
    """The trace *spec* describes, as the transport of *session* writes it."""
    raw = spec.get("raw")
    if isinstance(raw, Mapping):
        raw = base64.b64decode(raw["base64"], validate=True)
    return ProtocolTrace(
        channel_id=session.channel_id,
        direction=spec["direction"],
        protocol=spec["protocol"],
        summary=spec["summary"],
        raw=raw,
        metadata=dict(spec.get("metadata", {})),
        session_id=session.id,
        room_id=spec.get("room_id"),
    )


def emit(emitter: TraceEmitter | None, spec: Mapping[str, Any], session: VoiceSession) -> None:
    """Emits the trace through *emitter*, the one the channel set; none, nothing."""
    if emitter is not None:
        emitter(transport_trace(spec, session))
