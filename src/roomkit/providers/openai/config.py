"""OpenAI provider configuration."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from roomkit.providers.utils import KEEP_SECRETS_OUT_OF_ERRORS
from roomkit.providers.vendor_endpoint import OPENAI_BASE_URL, is_vendor_endpoint

_MAX_COMPLETION_TOKEN_MODEL_PREFIXES = ("gpt-4.1", "gpt-5", "gpt-6", "o1", "o3", "o4")
_FIXED_TEMPERATURE_MODEL_PREFIXES = ("gpt-5", "gpt-6", "o1", "o3", "o4")
_NAMESPACE_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
"""The names a Responses tool namespace takes."""


def refuses_max_tokens(model: str, base_url: str | None) -> bool:
    """Whether OpenAI's own endpoint refuses ``max_tokens`` for *model*, which
    then takes its output cap as ``max_completion_tokens``. Behind another
    ``base_url`` the server decides, and nothing is known."""
    return is_vendor_endpoint(base_url, OPENAI_BASE_URL) and model.startswith(
        _MAX_COMPLETION_TOKEN_MODEL_PREFIXES
    )


def refuses_custom_temperature(model: str, base_url: str | None) -> bool:
    """Whether OpenAI's own endpoint takes only the default ``temperature``
    for *model*. Behind another ``base_url`` nothing is known."""
    return is_vendor_endpoint(base_url, OPENAI_BASE_URL) and model.startswith(
        _FIXED_TEMPERATURE_MODEL_PREFIXES
    )


class OpenAIConfig(BaseModel):
    """OpenAI AI provider configuration.

    Attributes:
        api_key: API key for authentication, sent as the request's bearer
            token. ``None`` only beside a ``token_source``: a config with
            neither is refused.
        base_url: Custom base URL for OpenAI-compatible APIs (e.g., Ollama, LM Studio,
            Azure OpenAI, or other providers). If None, uses the default OpenAI API.
        model: Model identifier to use.
        max_tokens: Maximum tokens in the response; ``None`` sends no cap,
            and the endpoint decides. ``AIChannel(max_tokens=...)`` and a
            turn's own cap still set one.
    """

    model_config = KEEP_SECRETS_OUT_OF_ERRORS

    _vendor_rule_on_tool_turns: ClassVar[bool] = False
    """Whether this config's provider knows what its vendor takes of reasoning
    on a turn with tools, and applies that rule: a derivative that does sets it
    true and refuses ``supports_reasoning_effort_with_tools`` rather than
    ignore it (RFC §6.7)."""

    _vendor_names_thinking_field: ClassVar[bool] = False
    """Whether this config's provider sends a model's earlier reasoning where
    its vendor reads it: a derivative that does sets it true and refuses
    ``thinking_field`` rather than be told otherwise (RFC §6.4)."""

    api_key: SecretStr | None = None
    base_url: str | None = None
    model: str
    """Model identifier. Required so upgrading RoomKit cannot silently change
    a caller's model, cost, latency, or behavior."""
    max_tokens: int | None = 1024
    timeout: float = 30.0
    """HTTP request timeout in seconds. Override for servers that need
    longer (e.g. Ollama cold-starting a model on first request)."""
    connect_timeout: float = 5.0
    """TCP connect timeout in seconds, kept apart from ``timeout`` so a host
    that no longer accepts connections is given up on in seconds rather
    than after the read budget. The SDK's own default."""
    max_retries: int = 0
    """SDK-level retry count. Default 0 because RoomKit's RetryPolicy
    handles retries at the right layer with proper backoff and fallback."""
    include_stream_usage: bool = True
    """Request token usage in streaming responses via
    ``stream_options.include_usage``; it is included in the final
    :class:`StreamDone` event. Every tool round streams, so without it a
    turn reports no usage and prices at zero. Set False for an
    OpenAI-compatible server that rejects ``stream_options``."""
    use_max_completion_tokens: bool = False
    """Send the output cap as ``max_completion_tokens`` instead of the
    deprecated ``max_tokens``. OpenAI's newer models (o-series, gpt-5,
    gpt-4.1) reject ``max_tokens`` outright. Leave False for
    OpenAI-compatible servers (vLLM, LM Studio, older Azure deployments)
    that only understand ``max_tokens``. Official modern models are profiled
    automatically unless this field is explicitly set."""
    supports_custom_temperature: bool = True
    """When False, ``temperature`` is omitted from requests. OpenAI's
    reasoning models (o-series, gpt-5) accept only the default
    ``temperature=1`` and reject any other value with HTTP 400."""
    reasoning_effort: str | None = None
    """Reasoning depth for OpenAI reasoning models (o-series, gpt-5):
    ``"none"`` | ``"low"`` | ``"medium"`` | ``"high"`` | ``"xhigh"`` |
    ``"max"`` (availability varies by model). Controls how long the model
    reasons (quality vs latency/cost); the reasoning trace itself stays hidden
    in the Chat Completions API. ``None`` = the model's default. The turn's
    own effort outranks this one. On a turn with tools the model catalogue
    decides what is sent (RFC §6.7): the effort up to GPT-5.2, ``"none"``
    instead from GPT-5.4 on, and nothing at all for a model it does not tag or
    one behind ``base_url``, unless ``supports_reasoning_effort_with_tools``
    says otherwise. Only configure this for reasoning models — others reject
    the parameter."""
    default_headers: dict[str, str] | None = None
    """Extra HTTP headers sent on every request, passed to the SDK's
    ``default_headers``. Use for an OpenAI-compatible endpoint behind a
    reverse proxy that needs custom headers, or a non-Bearer
    ``Authorization`` scheme (e.g. Basic). ``None`` sends only the SDK's
    own headers; the ``api_key`` Bearer token is unaffected."""
    extra_body: dict[str, Any] | None = None
    """Extra JSON fields merged into every Chat Completions request body
    via the SDK's ``extra_body``. The route for server-specific params the
    OpenAI schema omits — e.g. vLLM guided decoding
    (``guided_json``/``guided_choice``) and extra sampling (``top_k``,
    ``repetition_penalty``, ``min_p``). ``None`` sends a vanilla body."""
    supports_response_schema: bool | None = None
    """Whether the server honours a ``json_schema`` response format (RFC §6.7).
    ``None`` keeps the provider's default; set it for a server behind
    ``base_url`` that differs, so a turn carrying a response schema is refused
    up front instead of answered in prose."""
    supports_response_schema_with_tools: bool | None = None
    """Whether the server takes a ``json_schema`` response format beside function
    tools and still lets the model call them. ``None`` keeps the provider's
    default (on for OpenAI's own endpoint, off behind a ``base_url``)."""
    supports_reasoning_effort_with_tools: bool | None = None
    """Whether the server takes ``reasoning_effort`` beside function tools (RFC
    §6.7), for a model the provider cannot know: one behind a ``base_url``, or
    on OpenAI's own endpoint one the catalogue does not tag. ``True`` sends the
    turn's effort on a turn with tools as on any other; ``False`` leaves it
    out. ``None`` leaves it out too, with a warning logged once when an effort
    is left out. A model the catalogue tags follows its tag whatever this says.
    Read by the OpenAI and LiteLLM providers; the configs of the derivatives
    that know their vendor's rule (Meta, Cerebras, xAI, OpenRouter, DeepSeek,
    MiniMax, Kimi, Qwen) refuse it."""
    thinking_field: str | None = None
    """The assistant message field this server reads a model's earlier
    reasoning from, for a server whose documentation asks for it back
    (``"reasoning_content"`` on Z.ai's GLM). A round or an answer that reasoned
    carries it there, and one that did not carries nothing. ``None`` sends no
    earlier reasoning (RFC §6.4): strict servers refuse a field they do not
    know, so it is never guessed. The configs of the derivatives that send
    reasoning where their vendor reads it (DeepSeek, MiniMax, Kimi, Cerebras)
    refuse it."""
    api: Literal["chat_completions", "responses"] = "chat_completions"
    """The HTTP API the provider speaks: ``"chat_completions"`` (``POST
    <base_url>/chat/completions``), or ``"responses"`` (``POST
    <base_url>/responses``). The choice is explicit: no failure makes the
    provider try the other API, nor ask again for a generation that failed.

    A Responses request is stateless and always streamed: ``store`` is false,
    no response id is sent, the system prompt goes as ``instructions`` and the
    conversation as ``input``; ``generate()`` reads the stream to its end. A
    call is handed to the tool loop only by the answer's terminal event, so an
    answer that ends before it, or fails, runs no tool. Inside one tool loop
    an answer's output items, its encrypted reasoning among them (asked with
    ``include: ["reasoning.encrypted_content"]``), go back as they came, with
    the ids and arguments the loop gave the calls; what cannot go back is
    refused before any request. The reasoning effort goes as
    ``reasoning.effort``, as the turn or this config states it. No output cap
    and no temperature are sent (``max_tokens``, ``use_max_completion_tokens``,
    ``supports_custom_temperature``, ``include_stream_usage`` and
    ``thinking_field`` are Chat Completions settings); ``extra_body`` adds any
    member the endpoint takes, ``{"max_output_tokens": 4096}`` say. A
    derivative's own Chat Completions rules do not apply to this API."""
    token_source: SkipJsonSchema[Callable[[], Awaitable[str]] | None] = Field(
        default=None, exclude=True, repr=False
    )
    """A host's source of renewable bearer tokens: an async callable returning
    the token a request sends in place of ``api_key``. It is asked before each
    request and before each try of one (``max_retries``), on either API and
    for ``list_models()``. A source that raises, or returns no token (an empty
    string), fails the request before anything is sent, as a final
    :class:`~roomkit.providers.ai.ProviderError` with ``before_request`` set:
    in the words of a ``ProviderError`` the source raised itself, else as "the
    token source gave no token"; the key is never sent in a token's place. A
    token is never repeated in a failure the provider raises, and the source
    is neither serialized nor shown in the config's repr. An
    ``Authorization`` among ``default_headers`` replaces the token as it
    replaces the key, and the source is then not asked. The source bounds its
    own I/O: cancelling a generation may cancel it."""
    tool_namespace: tuple[str, str] | None = None
    """On the Responses API, the namespace the tools are declared under, as
    ``(name, description)``: one ``namespace`` tool holding the function tools,
    each call sent back with the namespace, and a call the server makes in
    another namespace fails the answer before any tool runs. The name is 1 to
    64 letters, digits, ``_`` or ``-``. ``None`` declares the function tools
    flat. Chat Completions has no namespaces: the config refuses one there."""

    @field_validator("tool_namespace")
    @classmethod
    def _a_namespace_name(cls, value: tuple[str, str] | None) -> tuple[str, str] | None:
        """Refuse a namespace name the Responses API does not take."""
        if value is not None and not _NAMESPACE_NAME.fullmatch(value[0]):
            raise ValueError("tool_namespace name must be 1 to 64 letters, digits, '_' or '-'")
        return value

    @model_validator(mode="after")
    def _a_credential_and_an_api_for_each_setting(self) -> OpenAIConfig:
        """Refuse a config with neither a key nor a token source, and a tool
        namespace on Chat Completions, which would ignore it."""
        if self.api_key is None and self.token_source is None:
            raise ValueError(f"{type(self).__name__} needs an api_key or a token_source")
        if self.tool_namespace is not None and self.api != "responses":
            raise ValueError('tool_namespace is a Responses setting: set api="responses"')
        return self

    @field_validator("thinking_field")
    @classmethod
    def _refused_where_the_vendor_names_it(cls, value: str | None) -> str | None:
        """Refuse a field this config's provider already has from its vendor
        (RFC §6.4)."""
        if value is not None and cls._vendor_names_thinking_field:
            raise ValueError(
                f"{cls.__name__} takes no thinking_field: its provider sends "
                "reasoning where its vendor reads it"
            )
        return value

    @field_validator("supports_reasoning_effort_with_tools")
    @classmethod
    def _refused_where_the_vendor_rule_applies(cls, value: bool | None) -> bool | None:
        """Refuse a statement this config's provider would ignore: it applies
        its vendor's own rule on a turn with tools (RFC §6.7)."""
        if value is not None and cls._vendor_rule_on_tool_turns:
            raise ValueError(
                f"{cls.__name__} takes no supports_reasoning_effort_with_tools: its provider "
                "applies its vendor's own rule on a turn with tools"
            )
        return value

    def model_post_init(self, __context: Any) -> None:
        """Apply safe defaults for modern models on OpenAI's own endpoint."""
        if (
            refuses_max_tokens(self.model, self.base_url)
            and "use_max_completion_tokens" not in self.model_fields_set
        ):
            self.use_max_completion_tokens = True
        if (
            refuses_custom_temperature(self.model, self.base_url)
            and "supports_custom_temperature" not in self.model_fields_set
        ):
            self.supports_custom_temperature = False


class OpenAIImageConfig(BaseModel):
    """OpenAI image-generation provider configuration (RFC §25).

    Separate from :class:`OpenAIConfig` because it configures a different
    endpoint with a disjoint model lineup — sampling temperature, reasoning
    effort and completion caps mean nothing to ``/v1/images``, and an image
    model means nothing to Chat Completions.

    Attributes:
        api_key: API key for authentication.
        base_url: Custom base URL for an OpenAI-compatible images endpoint.
            ``None`` uses the default OpenAI API.
        model: Image model identifier (e.g. ``"gpt-image-2"``). Required, for
            the same reason the chat config requires one: upgrading RoomKit
            must not silently change a caller's cost or output.
        quality: ``"low"`` | ``"medium"`` | ``"high"`` | ``"auto"``, or ``None``
            for the model's default. Multiplies both the token count and the
            latency, so it is a deployment decision rather than a per-call one.
        background: ``"transparent"`` | ``"opaque"`` | ``"auto"``. Transparent
            requires a ``png`` or ``webp`` output format.
        output_format: ``"png"`` | ``"jpeg"`` | ``"webp"``. ``None`` leaves the
            vendor default, which the response reports back and this provider
            reads rather than assuming.
        timeout: HTTP request timeout in seconds. Higher than the chat default
            because a high-quality image routinely takes more than 30s.
        connect_timeout: TCP connect timeout in seconds, kept apart from
            ``timeout`` so a host that no longer accepts connections is given
            up on in seconds rather than after the read budget.

    No SDK retry: a paid generation is never retried automatically (RFC
    §25.2).
    """

    model_config = KEEP_SECRETS_OUT_OF_ERRORS

    api_key: SecretStr
    base_url: str | None = None
    model: str
    quality: str | None = None
    background: str | None = None
    output_format: str | None = None
    timeout: float = 120.0
    connect_timeout: float = 5.0
    default_headers: dict[str, str] | None = None
    """Extra HTTP headers sent on every request, passed to the SDK's
    ``default_headers`` — same role as on :class:`OpenAIConfig`."""
