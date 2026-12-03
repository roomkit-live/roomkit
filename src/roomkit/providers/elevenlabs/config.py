"""ElevenLabs Conversational AI configuration."""

from __future__ import annotations

from pydantic import BaseModel, Field, SecretStr, field_validator

from roomkit.providers.utils import KEEP_SECRETS_OUT_OF_ERRORS


class ElevenLabsRealtimeConfig(BaseModel):
    """Configuration for the ElevenLabs Conversational AI realtime provider.

    Attributes:
        api_key: ElevenLabs API key.
        agent_id: Pre-configured agent ID from the ElevenLabs dashboard.
        requires_auth: When True, use a signed URL for authentication
            (recommended for client-facing deployments).  When False,
            the ``api_key`` is sent as a header on the WebSocket.
        base_url: WebSocket base URL.  Override for regional endpoints
            (e.g. ``"wss://api.eu.residency.elevenlabs.io"`` for EU).
        tool_timeout_s: How long a client tool call may stay pending before
            the provider answers the agent with an error.  ``None`` (the
            default) leaves the wait to the channel, which bounds each call
            itself (``tool_timeout_seconds`` / ``tool_timeouts``, RFC §21.6):
            a bound set here caps the channel's, and a call cut here is
            abandoned: the channel cancels its handler and reports it
            cancelled.  The ElevenLabs agent applies its
            own per-tool timeout server-side; keep any bound set here above
            it so the agent's own timeout is what the user hears.
        response_idle_ms: Quiet period after the last audio chunk of a turn
            before the provider declares the response finished.  ElevenLabs
            sends no end-of-audio marker, so the end of a turn is inferred
            from silence on the audio stream.  A tool call in flight holds
            the turn open — the agent keeps speaking once the result lands.
    """

    model_config = KEEP_SECRETS_OUT_OF_ERRORS

    api_key: SecretStr = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    requires_auth: bool = False
    base_url: str = Field(default="wss://api.elevenlabs.io", min_length=1)
    tool_timeout_s: float | None = Field(default=None, gt=0)
    response_idle_ms: int = Field(default=800, gt=0)

    @field_validator("base_url")
    @classmethod
    def _validate_websocket_url(cls, value: str) -> str:
        if not value.startswith(("ws://", "wss://")):
            raise ValueError("base_url must use ws:// or wss://")
        return value
