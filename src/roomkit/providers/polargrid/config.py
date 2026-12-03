"""PolarGrid provider configuration."""

from __future__ import annotations

from pydantic import BaseModel, Field, SecretStr, field_validator

from roomkit.providers.polargrid.models import region_choices, resolve_region_id
from roomkit.providers.utils import KEEP_SECRETS_OUT_OF_ERRORS


class PolarGridConfig(BaseModel):
    """PolarGrid AI provider configuration.

    Wraps the PolarGrid chat-completions endpoint via the official
    ``polargrid-sdk`` async client. PolarGrid is a Canadian-hosted
    inference network with regional edges in Toronto, Vancouver, and
    Montreal — useful when data residency on Canadian soil matters.

    Attributes:
        api_key: PolarGrid API key (``pg_...``), sent as a Bearer token.
        model: Model identifier. Defaults to ``"qwen-3.8-27b"``, the one
            LLM PolarGrid serves fleet-wide (every public edge; verified
            against the autorouter 2026-09-02). ``"qwen-3.5-27b"`` was
            retired on 2026-08-20 and answers ``404 model_not_loaded``
            everywhere; ``"qwen-3.6-35b-a3b"`` is a customer pilot served
            from no public edge. What an edge actually loads is what
            ``list_models()`` reports.
        region: Region to pin. One of ``"toronto"``/``"vancouver"``/
            ``"montreal"`` (or the IDs ``"yto-01"``/``"yvr-02"``/
            ``"yul-01"``). ``None`` lets the SDK auto-route to the
            nearest edge that already serves the configured model
            (``routing_model``, polargrid-sdk 0.10.0) — convenient for
            dev, but pin a region in production when residency matters.
        max_tokens: Maximum tokens in the response, at least 1. More than
            polargrid-sdk's 4096 is sent as 4096, with a warning. ``None``
            sends 4096, or what the model's window leaves after the prompt:
            the SDK's own default (150) cuts an answer mid-sentence.
        top_p: Nucleus sampling probability (0.0-1.0).
        thinking: Toggle qwen's reasoning via the ``enable_thinking``
            request flag (polargrid-sdk 0.8.5+). ``True`` turns reasoning
            on — qwen emits it inline as ``<think>...</think>``, which the
            provider surfaces as ``AIResponse.thinking`` /
            ``StreamThinkingDelta``. ``False`` turns it off. ``None``
            (default) leaves the flag unset (model/edge default). The
            turn outranks it (RFC §6.7): ``thinking_budget`` (``0`` off,
            above ``0`` on), ``enable_thinking``, or a
            ``reasoning_effort`` of ``"none"``. Thinking responses are
            larger and slower, so raise ``timeout`` when enabling it, and
            a ``max_tokens`` set below 4096.
        timeout: HTTP request timeout in seconds.
        connect_timeout: TCP connect timeout in seconds, kept apart from
            ``timeout`` so a host that no longer accepts connections is given
            up on in seconds rather than after the read budget.
        max_retries: SDK-level retry count. Default 0 because RoomKit's
            RetryPolicy handles retries at the right layer with proper
            backoff and fallback.
        debug: Enable verbose logging in the underlying SDK.
    """

    model_config = KEEP_SECRETS_OUT_OF_ERRORS

    api_key: SecretStr
    model: str = "qwen-3.8-27b"
    region: str | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    top_p: float = 0.9
    thinking: bool | None = None
    timeout: float = 30.0
    connect_timeout: float = 5.0
    max_retries: int = 0
    debug: bool = False

    @field_validator("region")
    @classmethod
    def _validate_region(cls, value: str | None) -> str | None:
        """Reject an unknown pinned region at construction.

        The SDK does not validate ``region``: an unknown value is interpolated
        straight into ``https://api.<region>.edge.polargrid.ai``, so a typo
        like ``"yul-2"`` silently yields an unroutable host that only fails
        much later with an opaque DNS error. Fail here instead, loudly.
        """
        if value is None or resolve_region_id(value) is not None:
            return value
        raise ValueError(f"unknown PolarGrid region {value!r}. Valid: {region_choices()}")
