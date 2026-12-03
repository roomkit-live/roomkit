"""Ollama provider configuration."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, SecretStr, field_validator

from roomkit.providers.utils import KEEP_SECRETS_OUT_OF_ERRORS

#: Effort levels accepted by Ollama's ``think`` parameter for reasoning models.
ThinkEffort = Literal["low", "medium", "high"]


class OllamaConfig(BaseModel):
    """Ollama AI provider configuration.

    Wraps the native Ollama ``/api/chat`` endpoint via the
    ``ollama-python`` SDK. Prefer this over the OpenAI-compatible
    shim when the model is a reasoning model (DeepSeek-R1, Qwen 3
    thinking variants, etc.) because Ollama exposes the ``think``
    parameter and streams the reasoning content as a separate
    ``thinking`` field — both ignored by the OpenAI-compat endpoint.

    Attributes:
        host: Base URL of the Ollama server. Default points at the
            local daemon. The native API lives under ``/api`` on the
            same host; the SDK appends the path.
        model: Model identifier to use (e.g. ``"qwen3:8b"``,
            ``"llama3.2"``, ``"deepseek-r1:7b"``).
        max_tokens: Maximum tokens to generate in the response. Maps
            to Ollama's ``options.num_predict``. ``None`` lets the
            server pick its default.
        timeout: HTTP request timeout in seconds. Long default because
            local models cold-start on first request and reasoning
            models can take 30-60s before the first token.
        connect_timeout: TCP connect timeout in seconds, kept apart from
            ``timeout`` so a host that no longer accepts connections is given
            up on in seconds rather than after the read budget.
        max_retries: SDK-level retry count. Default 0 because
            RoomKit's RetryPolicy handles retries at the right layer
            with proper backoff and fallback.
        think: Whether and how hard the model should reason before
            answering. ``None`` (default) means "use the model's
            default" — reasoning models think, others don't.
            ``True``/``False`` force thinking on or off as a boolean.
            One of ``"low"``, ``"medium"``, ``"high"`` selects an
            effort level for models that take one (gpt-oss); a model
            that takes none refuses it (Ollama 0.17). The turn outranks
            it on what it states (RFC §6.7): ``thinking_budget`` (``0``
            off, above ``0`` on), ``enable_thinking`` and a
            ``reasoning_effort`` of ``"none"`` turn thinking off or on,
            and a ``reasoning_effort`` replaces a configured level. A
            turn's level is sent only when this is a level, the one sign
            the model takes levels.
        keep_alive: How long the model stays loaded in memory after
            the request. Maps to Ollama's ``keep_alive`` parameter.
            A duration string with a unit (``"5m"``, ``"30s"``) or an
            integer number of seconds — ``-1`` keeps the model loaded
            indefinitely, ``0`` unloads it immediately. A unit-less
            numeric string (e.g. ``"-1"`` from a text field) is coerced
            to an int, because Ollama parses a *string* as a Go duration
            and rejects one without a unit. ``None`` uses the server
            default (5 minutes).
        num_ctx: Context window size. Maps to ``options.num_ctx``.
            ``None`` uses the model's default (typically 2048 — bump
            for long contexts).
        top_p: Nucleus sampling cutoff. Maps to ``options.top_p``.
            ``None`` uses the model's default.
        top_k: Top-k sampling cutoff. Maps to ``options.top_k``.
            ``None`` uses the model's default.
        min_p: Minimum-probability sampling cutoff. Maps to
            ``options.min_p``. ``None`` uses the model's default.
        api_key: Bearer token for a protected Ollama endpoint — Ollama
            Cloud/Turbo, or a self-hosted server behind a reverse proxy
            that checks ``Authorization: Bearer``. Sent as the
            ``Authorization`` header. ``None`` (default) leaves auth to
            the SDK, which still falls back to the ``OLLAMA_API_KEY``
            environment variable when it is set. Prefer this field when
            the key comes from a secret manager rather than the process
            environment.
        headers: Extra HTTP headers attached to every request — for a
            reverse proxy that needs custom headers, or a non-Bearer
            ``Authorization`` scheme (e.g. Basic). ``api_key`` takes
            precedence over an ``Authorization`` entry supplied here.
            ``None`` (default) sends only the SDK's own headers.
    """

    model_config = KEEP_SECRETS_OUT_OF_ERRORS

    host: str = "http://localhost:11434"
    model: str = "llama3.2"
    max_tokens: int | None = None
    timeout: float = 120.0
    connect_timeout: float = 5.0
    max_retries: int = 0
    think: bool | ThinkEffort | None = None
    keep_alive: str | int | None = None
    num_ctx: int | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    api_key: SecretStr | None = None
    headers: dict[str, str] | None = None

    @field_validator("keep_alive", mode="before")
    @classmethod
    def _coerce_numeric_keep_alive(cls, value: object) -> object:
        """Turn a unit-less integer string into an int (seconds).

        Ollama reads a *string* ``keep_alive`` as a Go duration, which needs a
        unit — ``"-1"`` / ``"0"`` fail to parse and are silently ignored. The
        same values as integers mean "load forever" / "unload now", so coerce a
        bare integer string to int. A duration string (``"5m"``) is left alone.
        """
        if isinstance(value, str):
            text = value.strip()
            try:
                return int(text)
            except ValueError:
                return value
        return value
