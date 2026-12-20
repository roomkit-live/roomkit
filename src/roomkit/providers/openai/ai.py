"""OpenAI AI provider — generates responses via the OpenAI Chat Completions API,
or the Responses API (``OpenAIConfig.api``, the wire in ``responses.py``).

Reading what the endpoint sends back — reasoning conventions, tool-call
fragments, the overflow fact — lives in ``providers/ai/openai_dialect.py``,
shared with the other providers speaking this dialect. The request side stays
on the class: ``OpenAIAIProvider`` is the base of its derivatives (Azure,
Cerebras, DeepSeek, Kimi, LiteLLM, Meta, MiniMax, OpenRouter, Qwen, vLLM, xAI) that
override its request hooks (``_apply_sampling_kwargs``, ``_usage_from``, ``_provider_name``) and
inherit ``_build_messages`` as a tested part of their surface. That side is
not what keeps the module above the size signal, though: the two call paths,
``generate`` and ``generate_structured_stream``, each carry their own request
assembly, error mapping and result reading for the SDK's two response shapes.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar, NoReturn

from roomkit.providers._native_chat import native_answer, native_chat, native_events
from roomkit.providers._url_refusal import masking_url_refusal
from roomkit.providers.ai.base import (
    AIContext,
    AIMessage,
    AIProvider,
    AIResponse,
    AITool,
    AIToolCall,
    FirstToken,
    ModelInfo,
    ProviderError,
    StreamDone,
    StreamEvent,
    StreamTextDelta,
    StreamThinkingDelta,
    StreamToolCall,
    answered_by,
    error_body_failure,
    nonempty_stream,
    provider_error,
    stream_done,
    tool_call_of,
    unreadable_response,
)
from roomkit.providers.ai.chat_request import OPENAI_CHAT, ChatDialect, chat_messages
from roomkit.providers.ai.openai_dialect import (
    ThinkTagParser,
    ToolCallSlots,
    chat_finish_reason,
    choice_refusal,
    extract_think_tags,
    field_reasoning,
    json_schema_format,
    merge_thinking,
    message_refusal,
    message_tool_calls,
    overflow_fact,
    status_error_text,
)
from roomkit.providers.ai.reasoning import floored_effort, reasoning_floor
from roomkit.providers.ai.response_schema import (
    check_schema_answer,
    checked_stream,
    schema_for_generate,
)
from roomkit.providers.ai.tool_declaration import ToolNameRule, chat_tool_declarations
from roomkit.providers.openai import responses
from roomkit.providers.openai._bearer import BearerTokens, sdk_credential
from roomkit.providers.openai.config import OpenAIConfig
from roomkit.providers.openai.models import MODELS
from roomkit.providers.utils import (
    _aclose_stream,
    import_openai,
    openai_http_client,
    openai_timeout,
)
from roomkit.providers.vendor_endpoint import OPENAI_BASE_URL, is_vendor_endpoint

if TYPE_CHECKING:
    import httpx2

logger = logging.getLogger("roomkit.providers.openai.ai")

OPENAI_TOOL_NAMES = ToolNameRule("openai", r"[A-Za-z0-9_-]{1,128}")
"""The tool names OpenAI's endpoint accepts (measured 2026-10-02)."""

OPENAI_MAX_TOOLS = 128
"""The most tools OpenAI's endpoint accepts in one request, on the Chat
Completions and the Responses APIs alike, whatever the model: OpenAI documents
128, and answers more with a 400 ("array too long")."""

# Fallback only, for ids the catalog does not carry on OpenAI's endpoint (a
# snapshot newer than this release), and for subclasses that keep OpenAI's
# names. A model in the catalog is answered from there, and a server behind
# ``base_url`` decides what its own model reads.
_VISION_PREFIXES = (
    "gpt-5",
    "gpt-4o",
    "gpt-4.1",
    "gpt-4-turbo",
    "gpt-4-vision",
    "o1",
    "o3",
    "o4",
)


def _streamed_refusal(done: StreamDone) -> str | None:
    """Why a streamed answer was refused: the refusal text the deltas carried,
    or Azure's content filter stop."""
    refusal = done.metadata.get("refusal")
    if refusal:
        return refusal
    return "content_filter" if done.finish_reason == "content_filter" else None


def _whole(value: Any) -> int | None:
    """*value* when a server wrote it as a whole number, else ``None``."""
    return value if type(value) is int and value >= 0 else None


class OpenAIAIProvider(AIProvider):
    """AI provider using the OpenAI Chat Completions API."""

    _native_chat: AIProvider | None = None

    _install_extra: ClassVar[str] = "openai"
    """RoomKit extra that installs this provider's SDK, named in the import
    error. Every subclass here runs on the same ``openai`` package but ships
    its own extra, so the hint has to follow the class rather than the
    dependency — telling a DeepSeek user to install ``roomkit[openai]`` sends
    them to an extra they did not choose."""

    _chat_dialect: ClassVar[ChatDialect] = OPENAI_CHAT
    """How this endpoint renders a conversation: OpenAI's own rendering, which
    a derivative whose service differs replaces."""

    _response_schema_default: ClassVar[bool] = True
    """Whether this endpoint honours a ``json_schema`` response format when the
    config does not say. A derivative whose service only offers free-form JSON
    mode sets it false; ``supports_response_schema`` on the config overrides
    it either way, for a server behind ``base_url`` that differs."""

    _reasoning_left_out_logged: bool = False
    """Whether this provider already warned that a turn with tools left out a
    reasoning setting the config did not say the server takes: once per
    provider, set on the instance by the first warning."""

    _bearer: BearerTokens | None = None
    """The host's token source the SDK asks before each try, when the config
    gives one; ``None`` for a key. Kept to remove its tokens from failures."""

    def __init__(
        self, config: OpenAIConfig, *, transport: httpx2.AsyncBaseTransport | None = None
    ) -> None:
        """*transport* carries every request the SDK makes, inside the SDK's own
        default client, which keeps following redirects (each hop through the
        transport) and applies the per-request timeout: the seam for an
        outbound policy that judges the address actually dialled, or a
        ``MockTransport`` in a test. It is an httpx2 transport, the client the
        SDK runs on; one built on ``httpx`` raises ``TypeError`` here. The
        transport owns its connection pool and limits, and environment proxies
        are not read (httpx2 reads none beside a transport). It is closed with
        the provider. ``None`` leaves the SDK its default client."""
        self._config = config
        self._native_chat = native_chat(self, config, transport=transport)
        if self._native_chat is not None:
            return
        _openai = import_openai(type(self).__name__, type(self)._install_extra)
        self._api_status_error = _openai.APIStatusError
        self._api_connection_error = _openai.APIConnectionError
        credential, self._bearer = sdk_credential(
            config, config.default_headers, provider=self._provider_name
        )
        self._client = masking_url_refusal(
            lambda: _openai.AsyncOpenAI(
                api_key=credential,
                base_url=config.base_url,
                timeout=openai_timeout(_openai, config),
                max_retries=config.max_retries,
                default_headers=config.default_headers,
                http_client=openai_http_client(_openai, transport),
            )
        )

    @property
    def _provider_name(self) -> str:
        """Provider identifier used in error messages and telemetry."""
        return "openai"

    @property
    def _is_openai_endpoint(self) -> bool:
        """Whether this request goes to OpenAI's own endpoint, whose models
        and rules this provider knows: not a derivative's service, not a
        server behind ``base_url``."""
        base_url = getattr(self._config, "base_url", None)
        return self._provider_name == "openai" and is_vendor_endpoint(base_url, OPENAI_BASE_URL)

    @property
    def _tool_name_rule(self) -> ToolNameRule | None:
        """The tool names this endpoint accepts, checked before the request;
        ``None`` where the server decides (RFC §6.7)."""
        return OPENAI_TOOL_NAMES if self._is_openai_endpoint else None

    @property
    def max_tools(self) -> int | None:
        """OpenAI's maximum on its own endpoint, for both APIs; ``None`` where
        another server decides (a derivative's service, a server behind
        ``base_url``), as for its tool names (RFC §6.7)."""
        return OPENAI_MAX_TOOLS if self._is_openai_endpoint else None

    def _declare_tools(self, tools: list[AITool]) -> list[dict[str, Any]]:
        """The turn's tools as this endpoint declares them, their names checked."""
        rule = self._tool_name_rule
        if rule is not None:
            rule.check(tool.name for tool in tools)
        return chat_tool_declarations(tools)

    @property
    def model_name(self) -> str:
        return self._config.model

    @property
    def supports_vision(self) -> bool:
        """Whether the configured model accepts image input.

        Read from the offline catalog, which states it per model, rather than
        from a prefix table that has to be remembered on every release — the
        prefix form predated GPT-5 entirely and silently reported the whole
        current lineup as text-only, dropping images before they reached
        the wire.
        """
        entry = self.catalog_entry()
        if entry is not None and entry.supports_vision is not None:
            return entry.supports_vision
        if self._provider_name == "openai" and not self._is_openai_endpoint:
            # A server behind base_url decides what its model reads: OpenAI's
            # model names say nothing of a local one (RFC §6.7).
            return True
        return self._config.model.startswith(_VISION_PREFIXES)

    @property
    def supports_streaming(self) -> bool:
        return True

    @property
    def supports_structured_streaming(self) -> bool:
        return True

    @property
    def supports_response_schema(self) -> bool:
        """The config's answer when it gives one, else this endpoint's default.

        An OpenAI-compatible server decides for itself whether it applies a
        ``json_schema`` response format, so the host that knows the server
        states it on the config rather than the class guessing.
        """
        configured = getattr(self._config, "supports_response_schema", None)
        return self._response_schema_default if configured is None else configured

    @property
    def supports_response_schema_with_tools(self) -> bool:
        """OpenAI's own endpoint takes a strict ``json_schema`` format beside
        function tools. Behind a ``base_url`` it depends on the server, and a
        grammar-constrained one (vLLM, llama.cpp) cannot call a tool under the
        constraint, so it is off unless the config says otherwise."""
        configured = getattr(self._config, "supports_response_schema_with_tools", None)
        if configured is not None:
            return configured
        base_url = getattr(self._config, "base_url", None)
        return self.supports_response_schema and is_vendor_endpoint(base_url, OPENAI_BASE_URL)

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Curated, offline catalog of OpenAI chat/multimodal models."""
        return list(MODELS)

    async def list_models(self) -> list[ModelInfo]:
        """List every model id the configured endpoint exposes.

        The OpenAI ``/v1/models`` response carries only ids — metadata for
        known chat models is backfilled from the curated catalog. The raw
        list also includes non-chat models (embeddings, audio); they pass
        through unfiltered since the endpoint reports no capability field.
        """
        if self._native_chat is not None:
            return await self._native_chat.list_models()
        try:
            page = await self._client.models.list()
        except Exception as exc:
            if self._bearer is None:
                raise
            # A token the failure or an exception chained to it repeats goes
            # no further than here: the failure as a provider error, unchained.
            error = self._wrap_error(exc)
            if not (self._bearer.kept_out_of(error) or self._bearer.held_in(exc)):
                raise
            raise error from None
        live = [ModelInfo(id=m.id) for m in page.data]
        return self._listing(live)

    @property
    def _speaks_responses(self) -> bool:
        """Whether the config asks for the Responses API (``OpenAIConfig.api``)."""
        return getattr(self._config, "api", "chat_completions") == "responses"

    def _build_messages(
        self,
        messages: list[AIMessage],
        system_prompt: str | None = None,
    ) -> list[dict[str, Any]]:
        """The conversation as this endpoint reads it (``chat_request``)."""
        return chat_messages(
            messages, system_prompt, self._dialect(), provider=self._provider_name
        )

    def _dialect(self) -> ChatDialect:
        """This endpoint's rendering, reasoning in the field the config names
        when it names one (RFC §6.4)."""
        field = getattr(self._config, "thinking_field", None)
        if field is None:
            return self._chat_dialect
        return replace(self._chat_dialect, thinking_field=field)

    def _token_limit_kwarg(self, value: int | None) -> dict[str, int]:
        """Build the output-cap kwarg under the name the endpoint expects;
        none for no cap (``max_tokens=None``), which leaves it to the endpoint.

        OpenAI's newer models reject the deprecated ``max_tokens`` and require
        ``max_completion_tokens``; OpenAI-compatible servers (vLLM, older Azure)
        only understand ``max_tokens``. ``use_max_completion_tokens`` on the
        config selects between them.
        """
        if value is None:
            return {}
        key = "max_completion_tokens" if self._config.use_max_completion_tokens else "max_tokens"
        return {key: value}

    def _apply_sampling_kwargs(self, kwargs: dict[str, Any], context: AIContext) -> None:
        """Add temperature and reasoning_effort to a request when applicable.

        Temperature is dropped for models that only accept the default
        (``supports_custom_temperature=False``). The turn's own effort
        outranks the configured one, so a per-room or per-turn override
        reaches the wire rather than being shadowed by static config; on a
        turn with tools it becomes what the endpoint accepts there
        (``_tool_turn_effort``, RFC §6.7).
        """
        if context.temperature is not None and self._config.supports_custom_temperature:
            kwargs["temperature"] = context.temperature
        effort = self._turn_effort(context)
        if context.tools:
            effort = self._tool_turn_effort(effort)
        if effort is not None:
            kwargs["reasoning_effort"] = effort

    def _turn_effort(self, context: AIContext) -> str | None:
        """The turn's effort over the configured one; where the turn states
        off, the least effort OpenAI's catalogue says the model takes: ``none``
        from GPT-5.1, ``minimal`` on GPT-5, ``low`` on o3, GPT-6 Astra, GPT-6.1
        Sol and GPT-6.2 (RFC §6.7). A model that does not reason, or one behind
        a ``base_url``, has no floor."""
        floor = reasoning_floor(self.catalog_entry()) if self._is_openai_endpoint else None
        return floored_effort(context, self._config.reasoning_effort, floor)

    def _check_model_serves(self, context: AIContext) -> None:
        """Refuse, before a Chat Completions request, a turn OpenAI's endpoint
        refuses its model (RFC §6.7), as the catalogue states it: a model Chat
        Completions does not serve, which the Responses API does, or function
        tools for one that takes none there. Behind a ``base_url`` the server
        decides."""
        if not self._is_openai_endpoint:
            return
        info = self.catalog_entry()
        capabilities = info.capabilities if info is not None else []
        model = self._config.model
        if "responses_only" in capabilities:
            refused = (
                f"{model} is served by OpenAI's Responses API only, not Chat Completions: "
                'set api="responses" on the config'
            )
        elif context.tools and "chat_tools_refused" in capabilities:
            refused = f"{model} takes no function tools on Chat Completions"
        else:
            return
        raise ProviderError(
            refused, provider=self._provider_name, context_overflow=False, before_request=True
        )

    def _tool_turn_effort(self, effort: str | None) -> str | None:
        """The reasoning effort a turn with tools sends on this endpoint.

        Read from the catalogue on OpenAI's own endpoint: a model tagged
        ``tools_reasoning_none`` takes function tools only with ``none``, sent
        even unset since leaving it out answers 400 on the models that default
        higher; one tagged ``tools_reasoning_effort`` takes *effort*. Any other
        model, and any model behind a ``base_url`` or an Azure deployment name,
        whose real model this provider cannot know, sends what the config
        states of the server (``_tool_turn_setting``, RFC §6.7).
        """
        if self._is_openai_endpoint:
            info = self.catalog_entry()
            capabilities = info.capabilities if info is not None else []
            if "tools_reasoning_none" in capabilities:
                return "none"
            if "tools_reasoning_effort" in capabilities:
                return effort
        return self._tool_turn_setting(effort)

    def _tool_turn_setting[T](self, setting: T | None) -> T | None:
        """The reasoning *setting* a turn with tools carries where no catalogue
        speaks for the model: kept where the config says the server takes it
        there, else left out, an unsaid one warned of once (RFC §6.7)."""
        stated = getattr(self._config, "supports_reasoning_effort_with_tools", None)
        if stated is None and setting is not None:
            self._warn_reasoning_left_out(setting)
        return setting if stated else None

    def _warn_reasoning_left_out(self, setting: object) -> None:
        """Warn, once per provider, that a turn with tools left out *setting*
        because the config does not say the server takes it there."""
        if self._reasoning_left_out_logged:
            return
        self._reasoning_left_out_logged = True
        logger.warning(
            "%s: reasoning setting %r left out of a turn with tools, since nothing says "
            "the server behind model %r takes it there; set "
            "supports_reasoning_effort_with_tools=True on the config if it does, or False "
            "to leave it out without this warning (RFC 6.7)",
            self._provider_name,
            setting,
            self._config.model,
        )

    def _apply_extra_body(self, kwargs: dict[str, Any]) -> None:
        """Merge configured ``extra_body`` (server-specific request fields).

        Carries params the OpenAI schema omits — vLLM guided decoding and
        extra sampling knobs — through the SDK's ``extra_body`` passthrough.
        Merges into any ``extra_body`` a subclass already populated (e.g.
        OpenRouter's ``reasoning``) instead of replacing it; keys already set
        on the request win, so static config never clobbers a per-turn value.
        """
        if self._config.extra_body:
            kwargs["extra_body"] = {**self._config.extra_body, **kwargs.get("extra_body", {})}

    def _apply_response_format(self, kwargs: dict[str, Any], context: AIContext) -> None:
        """Constrain the answer to the turn's response schema, in strict mode.

        Raises ``ResponseSchemaError`` before the request when this provider or
        this turn cannot carry the schema (RFC §6.7).
        """
        schema = schema_for_generate(
            context,
            supported=self.supports_response_schema,
            with_tools=self.supports_response_schema_with_tools,
            provider=self._provider_name,
        )
        if schema is not None:
            kwargs["response_format"] = json_schema_format(schema)

    def _check_schema_answer(
        self, context: AIContext, choice: Any, content: str, tool_calls: list[AIToolCall]
    ) -> None:
        """Refuse a constrained answer that did not deliver its JSON document.
        A round that hands the loop calls is a step of the loop, not the
        answer: decided on the calls read off the message, as the stream
        decides on the calls it emits, never on the raw entries (RFC §6.7)."""
        if context.response_schema is None or tool_calls:
            return
        check_schema_answer(
            content,
            schema=context.response_schema,
            provider=self._provider_name,
            refusal=choice_refusal(choice),
            finish_reason=chat_finish_reason(getattr(choice, "finish_reason", None)),
        )

    @staticmethod
    def _usage_from(raw: Any) -> dict[str, int]:
        """Map an OpenAI-shaped usage object to roomkit's canonical counters.

        ``prompt_tokens`` includes cache reads and explicit cache writes, while
        roomkit reports those counters separately. Subtract both from ordinary
        input so a budget or cost dashboard cannot charge them twice.

        A counter the server leaves out stays unknown, never 0, which a budget
        would read as a free generation (RFC §6.4): without ``prompt_tokens``
        there is no input count, nor a cache read, which is a share of the
        prompt and bounded by it. A cache write the usage reports beside its
        details, which the SDK leaves as the server wrote it, is none unless
        it is a whole number.
        """
        prompt = getattr(raw, "prompt_tokens", None)
        completion = getattr(raw, "completion_tokens", None)
        details = getattr(raw, "prompt_tokens_details", None)
        cached = (getattr(details, "cached_tokens", 0) if details else 0) or 0
        written = (
            _whole(getattr(details, "cache_write_tokens", None) if details else None)
            or _whole(getattr(raw, "cache_write_tokens", None))
            or 0
        )
        usage: dict[str, int] = {}
        if prompt is not None:
            cached = min(cached, max(prompt, 0))
            usage["input_tokens"] = max(prompt - cached - written, 0)
        if completion is not None:
            usage["output_tokens"] = completion
        if cached and prompt is not None:
            usage["cache_read_input_tokens"] = cached
        if written:
            usage["cache_creation_input_tokens"] = written
        return {**usage, **OpenAIAIProvider._reasoning_detail(raw)}

    @staticmethod
    def _reasoning_detail(raw: Any) -> dict[str, int]:
        """``reasoning_tokens``, when the usage object reports it.

        A detail of ``completion_tokens``, which already counts it: exposed,
        never priced apart (``ModelPricing.cost_for`` ignores it).
        """
        details = getattr(raw, "completion_tokens_details", None)
        reasoning = (getattr(details, "reasoning_tokens", 0) if details else 0) or 0
        return {"reasoning_tokens": reasoning} if reasoning else {}

    # -- Non-streaming ---------------------------------------------------------

    async def generate(self, context: AIContext) -> AIResponse:
        if self._native_chat is not None:
            return await native_answer(self, self._native_chat, context)
        if self._speaks_responses:
            return await self._responses_generate(context)
        self._check_model_serves(context)
        messages = self._build_messages(context.messages, context.system_prompt)

        kwargs: dict[str, Any] = {
            "model": self._config.model,
            **self._token_limit_kwarg(context.max_tokens or self._config.max_tokens),
            "messages": messages,
        }
        self._apply_sampling_kwargs(kwargs, context)
        self._apply_extra_body(kwargs)
        self._apply_response_format(kwargs, context)

        if context.tools:
            kwargs["tools"] = self._declare_tools(context.tools)

        response = await self._complete(kwargs)
        return self._response_of(response, context)

    def _response_of(self, response: Any, context: AIContext) -> AIResponse:
        """What the loop reads of a completion that is not streamed: its
        usage, its answer and reasoning as the stream reads them, its calls
        and any refusal, its constrained answer checked (RFC §6.7)."""
        # What the request cost, read before anything else: a response with
        # no choice still billed its input.
        usage = self._usage_from(response.usage) if response.usage else {}
        if not response.choices:
            self._check_schema_answer(context, None, "", [])
            metadata = answered_by(response.model, self._config.model)
            return AIResponse(content="", usage=usage, metadata=metadata)

        choice = response.choices[0]
        # A message the server sent null reads as an empty one, as on the stream.
        message = getattr(choice, "message", None)
        finish_reason = chat_finish_reason(choice.finish_reason)
        tool_calls = message_tool_calls(message, finish_reason)

        # Extract <think>...</think> tags from response text.
        thinking, content = extract_think_tags(getattr(message, "content", None) or "")
        thinking = merge_thinking(thinking, field_reasoning(message))
        self._check_schema_answer(context, choice, content, tool_calls)

        return AIResponse(
            content=content,
            thinking=thinking,
            finish_reason=finish_reason,
            usage=usage,
            metadata=answered_by(response.model, self._config.model, message_refusal(message)),
            tool_calls=tool_calls,
        )

    # -- Streaming -------------------------------------------------------------

    async def generate_structured_stream(self, context: AIContext) -> AsyncIterator[StreamEvent]:
        """Yield structured events with ``<think>`` tag parsing.

        Text inside ``<think>...</think>`` is yielded as
        :class:`StreamThinkingDelta`; everything else as
        :class:`StreamTextDelta`.  Tool calls are collected from the final
        chunks and yielded as :class:`StreamToolCall`. A response schema is
        checked before the done event (RFC §6.7).
        """
        if self._native_chat is not None:
            async with native_events(self, self._native_chat, context) as events:
                async for event in events:
                    yield event
            return
        events = (
            self._responses_events(context)
            if self._speaks_responses
            else self._stream_events(context)
        )
        stream = checked_stream(
            events,
            context,
            provider=self._provider_name,
            refusal=_streamed_refusal,
        )
        try:
            async for event in stream:
                yield event
        finally:
            await _aclose_stream(stream)

    async def _stream_events(self, context: AIContext) -> AsyncIterator[StreamEvent]:
        """The streamed call itself."""
        self._check_model_serves(context)
        messages = self._build_messages(context.messages, context.system_prompt)
        kwargs: dict[str, Any] = {
            "model": self._config.model,
            "messages": messages,
            "stream": True,
        }
        if self._config.include_stream_usage:
            kwargs["stream_options"] = {"include_usage": True}
        self._apply_sampling_kwargs(kwargs, context)
        self._apply_extra_body(kwargs)
        self._apply_response_format(kwargs, context)
        kwargs.update(self._token_limit_kwarg(context.max_tokens or self._config.max_tokens))
        if context.tools:
            kwargs["tools"] = self._declare_tools(context.tools)

        first_token = FirstToken(self)
        parser = ThinkTagParser()

        # Accumulate tool call deltas across chunks
        tool_call_slots = ToolCallSlots()
        finish_reason: str | None = None
        usage: dict[str, int] = {}
        refusal_parts: list[str] = []
        model: str | None = None

        try:
            response = await self._client.chat.completions.create(**kwargs)
            async for chunk in nonempty_stream(response):
                model = getattr(chunk, "model", None) or model
                # With include_usage, the final chunk has usage but empty choices
                if hasattr(chunk, "usage") and chunk.usage:
                    usage = self._usage_from(chunk.usage)
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                finish_reason = chunk.choices[0].finish_reason or finish_reason
                refusal = getattr(delta, "refusal", None)
                if isinstance(refusal, str):
                    refusal_parts.append(refusal)

                # Accumulate streamed tool call deltas
                if hasattr(delta, "tool_calls") and delta.tool_calls:
                    for tc_delta in delta.tool_calls:
                        # Surface the call while it is being composed. The
                        # complete StreamToolCall below remains the unit of
                        # execution and persistence.
                        composed = tool_call_slots.fold_object(tc_delta, tc_delta.id)
                        if composed is not None:
                            yield composed

                # OpenAI-compatible reasoning models (DeepSeek-R1, vLLM with a
                # reasoning parser) stream reasoning in a dedicated field instead
                # of inline <think> tags. Surface it as thinking when present.
                reasoning = field_reasoning(delta)
                if reasoning:
                    first_token.seen()
                    yield StreamThinkingDelta(thinking=reasoning)

                # Process text content through the think-tag parser
                text = delta.content if hasattr(delta, "content") else None
                if text:
                    for kind, segment in parser.feed(text):
                        first_token.seen()
                        if kind == "thinking":
                            yield StreamThinkingDelta(thinking=segment)
                        else:
                            yield StreamTextDelta(text=segment)

            # Flush any remaining buffered text from the parser
            for kind, segment in parser.flush():
                first_token.seen()
                if kind == "thinking":
                    yield StreamThinkingDelta(thinking=segment)
                else:
                    yield StreamTextDelta(text=segment)

            # Yield accumulated tool calls
            ended = chat_finish_reason(finish_reason)
            for call in tool_call_slots.calls(ended):
                yield call

            yield stream_done(ended, usage, model, self._config.model, "".join(refusal_parts))

        except Exception as exc:
            self._raise_failure(exc)

    # -- Responses -------------------------------------------------------------

    def _responses_body(self, context: AIContext) -> dict[str, Any]:
        """The body of a Responses request for *context*.

        What is refused before any request, in order: a response schema the
        server does not take, an image that cannot be sent, an earlier
        answer's output that cannot go back as it came, a tool name the
        vendor refuses. The effort goes as the turn or the config states it:
        what a turn with tools takes was measured on Chat Completions.
        """
        schema = schema_for_generate(
            context,
            supported=self.supports_response_schema,
            with_tools=self.supports_response_schema_with_tools,
            provider=self._provider_name,
        )
        items = responses.responses_input(context.messages, provider=self._provider_name)
        tools = context.tools or []
        rule = self._tool_name_rule
        if rule is not None:
            rule.check(tool.name for tool in tools)
        return responses.request_body(
            model=self._config.model,
            items=items,
            tools=tools,
            namespace=getattr(self._config, "tool_namespace", None),
            schema=schema,
            instructions=context.system_prompt,
            effort=self._turn_effort(context),
            extra_body=self._config.extra_body,
        )

    async def _responses_events(self, context: AIContext) -> AsyncIterator[StreamEvent]:
        """One Responses answer as the provider's stream: its text and
        reasoning as they come, then, at its terminal event alone, its calls
        and its end. An answer that ends before its terminal event fails
        after what it gave, and its calls are never handed on.

        The request goes through the SDK's client (its credential, retries
        and timeouts) and its events are read raw: the SDK's typed events
        would only be turned back into the JSON they came as.
        """
        body = self._responses_body(context)
        namespace = getattr(self._config, "tool_namespace", None)
        fold = responses.ResponsesFold(
            namespace=namespace[0] if namespace else None,
            asked=self._config.model,
            provider=self._provider_name,
        )
        _openai = import_openai(type(self).__name__, type(self)._install_extra)
        first_token = FirstToken(self)
        try:
            stream = await self._client.post(
                "/responses",
                body=body,
                cast_to=object,
                stream=True,
                stream_cls=_openai.AsyncStream[object],
                options={"security": {"bearer_auth": True}},
            )
            try:
                # A server that answers JSON in place of its stream gave the
                # whole response, read as a terminal event's is.
                if "json" in stream.response.headers.get("content-type", "").lower():
                    for event in fold.whole(json.loads(await stream.response.aread())):
                        if isinstance(event, StreamTextDelta | StreamThinkingDelta):
                            first_token.seen()
                        yield event
                    return
                async for data in stream:
                    events, ended = fold.take(data)
                    for event in events:
                        if isinstance(event, StreamTextDelta | StreamThinkingDelta):
                            first_token.seen()
                        yield event
                    if ended:
                        return
            finally:
                await stream.close()
            raise responses.malformed(
                "Responses stream ended before its terminal event", provider=self._provider_name
            )
        except Exception as exc:
            self._raise_failure(exc)

    async def _responses_generate(self, context: AIContext) -> AIResponse:
        """A Responses answer read whole: its stream read to its end, its
        constrained answer checked (RFC §6.7)."""
        text: list[str] = []
        thinking: list[str] = []
        calls = []
        stream = self.generate_structured_stream(context)
        try:
            async for event in stream:
                if isinstance(event, StreamTextDelta):
                    text.append(event.text)
                elif isinstance(event, StreamThinkingDelta):
                    thinking.append(event.thinking)
                elif isinstance(event, StreamToolCall):
                    calls.append(tool_call_of(event))
                elif isinstance(event, StreamDone):
                    return AIResponse(
                        content="".join(text),
                        thinking="".join(thinking) or None,
                        finish_reason=event.finish_reason,
                        usage=event.usage,
                        metadata=event.metadata,
                        tool_calls=calls,
                    )
        finally:
            await _aclose_stream(stream)
        raise responses.malformed(
            "Responses stream ended before its terminal event", provider=self._provider_name
        )

    async def _complete(self, kwargs: dict[str, Any]) -> Any:
        """One completion request, not streamed: its response as a chat
        completion, or the failure the SDK raised or the body stands for."""
        t0 = time.monotonic()
        try:
            response = await self._client.chat.completions.create(**kwargs)
        except ProviderError:
            raise
        except Exception as exc:
            self._raise_failure(exc)
        self._record_ttfb(t0)
        try:
            return self._completion_of(response)
        except ProviderError as error:
            # An error object the server answered with may repeat the token.
            if self._bearer is not None and self._bearer.kept_out_of(error):
                raise error from None
            raise

    def _completion_of(self, response: Any) -> Any:
        """*response* as a chat completion, or the failure it stands for (RFC
        §6.7): an error object a gateway answered with 200 reads as the
        status it names; a body that is no completion (a page the SDK handed
        back as it came) is unreadable."""
        error = getattr(response, "error", None)
        if error:
            raise error_body_failure(error, provider=self._provider_name)
        if not hasattr(response, "choices"):
            raise unreadable_response(self._provider_name, "not a chat completion")
        return response

    def _raise_failure(self, exc: Exception) -> NoReturn:
        """Raise the provider error *exc* reads as (:meth:`_wrap_error`), from
        it. With a token source, a token the failure repeats is replaced by
        ``[***]``; when the failure or any exception chained to *exc* repeats
        one, the SDK's exception is not chained."""
        error = self._wrap_error(exc)
        bearer = self._bearer
        if bearer is not None and (bearer.kept_out_of(error) or bearer.held_in(exc)):
            raise error from None
        raise error from exc

    def _wrap_error(self, exc: Exception) -> ProviderError:
        """The provider error an SDK failure reads as, on both modes
        (:func:`provider_error`): the SDK's connection error is a lost
        connection, and a status error carries what it says of the context
        window and the whole body the server answered with
        (:func:`status_error_text`)."""
        status_error = isinstance(exc, self._api_status_error)
        return provider_error(
            exc,
            provider=self._provider_name,
            transport=isinstance(exc, self._api_connection_error),
            context_overflow=overflow_fact(exc) if status_error else None,
            message=status_error_text(exc) if status_error else None,
        )

    async def generate_stream(self, context: AIContext) -> AsyncIterator[str]:
        """Yield text deltas (thinking content filtered out)."""
        async for event in self.generate_structured_stream(context):
            if isinstance(event, StreamTextDelta):
                yield event.text

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        if self._native_chat is not None:
            return await self._native_chat.close()
        await self._client.close()
