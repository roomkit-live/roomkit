"""Translate RoomKit messages and context into a Gemini request.

The provider in ``ai.py`` owns the client, the call and the stream. This
module owns the other direction: how an ``AIMessage`` history, its images,
its tool calls and their thought signatures become the ``Content`` list and
the ``GenerateContentConfig`` the Gemini API accepts. It sits beside
``schema.py`` for the same reason that one does — request shaping reads on
its own, away from stream parsing.

``types`` is the SDK's ``google.genai.types`` module, handed in by the
provider rather than imported here: the SDK is an optional dependency that
``sdk.build_genai_client`` loads lazily, and the provider is what holds it.
"""

from __future__ import annotations

import base64
import warnings
from collections.abc import Collection
from typing import Any

from roomkit._text import fence, identifier, json_line
from roomkit.providers.ai.base import (
    AIContext,
    AIImagePart,
    AIMessage,
    AITextPart,
    AIThinkingPart,
    AIToolCallPart,
    AIToolResultPart,
    ProviderError,
)
from roomkit.providers.ai.image_parts import image_part_payload
from roomkit.providers.ai.reasoning import nearest_level, thinking_switch
from roomkit.providers.gemini.config import GeminiConfig
from roomkit.providers.gemini.models import CANNOT_STOP, TAKES_LEVELS, TAKES_MINIMAL, TAKES_XHIGH
from roomkit.providers.gemini.schema import function_declaration


def _part_signature(part: AIToolCallPart) -> bytes | None:
    """Decode the thought_signature a tool call carries, if any.

    Stored base64 in the part's metadata (a portable str), sent to Gemini
    as the raw bytes it emitted.
    """
    sig = part.metadata.get("thought_signature")
    return base64.b64decode(sig) if sig else None


def _round_signature(parts: list[Any]) -> bytes | None:
    """Decode the first thought_signature carried by a round's tool calls.

    ``None`` when no call in the round carries one — nothing to borrow,
    and the request will be rejected if the model was thinking.
    """
    for p in parts:
        if isinstance(p, AIToolCallPart):
            sig = _part_signature(p)
            if sig is not None:
                return sig
    return None


def format_messages(
    types: Any, messages: list[AIMessage], *, signed_calls: bool = False
) -> list[Any]:
    """Convert AIMessage list to Gemini Content format.

    *signed_calls* says the model refuses, in the current turn, a function
    call without its thought signature (Gemini 3, measured 2026-10-03). A
    round of that turn none of whose calls carries one is another vendor's,
    a round a fallback provider received (RFC §6.4): it goes back as text,
    its calls and their results, the only form such a model takes for calls
    it did not make. An earlier turn's round goes back as it is: the model
    checks signatures in the current turn only.
    """
    contents = []
    as_text: set[str] = set()
    turn_start = _current_turn_start(messages) if signed_calls else len(messages)
    for index, msg in enumerate(messages):
        parts = msg.content if isinstance(msg.content, list) else []
        calls = [p for p in parts if isinstance(p, AIToolCallPart)]
        results = [p for p in parts if isinstance(p, AIToolResultPart)]
        if calls and index >= turn_start and _round_signature(calls) is None:
            as_text |= {call.id for call in calls}
            contents.append(_round_as_text(types, parts))
        elif calls:
            # Model message with function calls
            contents.append(types.Content(role="model", parts=_model_call_parts(types, parts)))
        elif results and any(result.tool_call_id in as_text for result in results):
            contents.append(_results_as_text(types, results))
        elif results:
            contents.extend(_tool_result_contents(types, parts))
        else:
            role = "model" if msg.role == "assistant" else "user"
            parts = format_content(types, msg.content)
            contents.append(types.Content(role=role, parts=parts))
    return contents


def _current_turn_start(messages: list[AIMessage]) -> int:
    """Where the current turn starts: just after the last user message that
    is not a round's results."""
    for index in range(len(messages) - 1, -1, -1):
        msg = messages[index]
        results = isinstance(msg.content, list) and any(
            isinstance(p, AIToolResultPart) for p in msg.content
        )
        if msg.role == "user" and not results:
            return index + 1
    return 0


def _round_as_text(types: Any, content: list[Any]) -> Any:
    """Another vendor's round as the model reads it in text: what it said,
    then each call it made. Its reasoning is that vendor's and stays out."""
    lines = [p.text for p in content if isinstance(p, AITextPart) and p.text.strip()]
    lines += [
        f"I called {identifier(p.name, 'tool')}({json_line(p.arguments)})."
        for p in content
        if isinstance(p, AIToolCallPart)
    ]
    return types.Content(role="model", parts=[types.Part.from_text(text="\n".join(lines))])


def _results_as_text(types: Any, results: list[AIToolResultPart]) -> Any:
    """The results of another vendor's calls, as a user turn: their text,
    then the images they carry, as a structured result carries them."""
    lines: list[str] = []
    images: list[Any] = []
    for result in results:
        text, parts = result.split_for_message()
        verb = "failed" if result.is_error else "returned"
        # What the tool returned is data, set apart in a block it cannot close.
        lines.append(f"{identifier(result.name, 'tool')} {verb}:\n{fence('tool_result', text)}")
        images.extend(_image_part(types, image) for image in parts)
    return types.Content(role="user", parts=[types.Part.from_text(text="\n".join(lines)), *images])


def _model_call_parts(types: Any, content: list[Any]) -> list[Any]:
    """Parts of a model turn that carries function calls, replayed signed.

    The round's signature is lent to the calls Gemini left unsigned: the API
    emits the thought_signature on the FIRST functionCall part of a parallel
    group only, but its validator rejects any history functionCall part
    without one ("Function call is missing a thought_signature", observed
    live on gemini-3.5-flash with a 2-call round). Reusing the group's
    signature satisfies it. Resolved by scanning the whole message up front
    rather than carried forward as the loop meets it: the signature is not
    guaranteed to reach the part that ends up first, and a call preceding
    the signed one would otherwise replay bare — the very 400 this borrowing
    exists to prevent.
    """
    round_sig = _round_signature(content)
    parts = []
    for p in content:
        if isinstance(p, AITextPart):
            parts.append(types.Part.from_text(text=p.text))
        elif isinstance(p, AIToolCallPart):
            own_sig = _part_signature(p)
            sig = own_sig if own_sig is not None else round_sig
            if sig is None:
                parts.append(types.Part.from_function_call(name=p.name, args=p.arguments))
                continue
            # No ``thought=True`` here — a signed functionCall part is NOT a
            # thought part, and flagging it as one desyncs Google's validator
            # from the shape it originally streamed.
            parts.append(
                types.Part(
                    function_call=types.FunctionCall(name=p.name, args=p.arguments),
                    thought_signature=sig,
                )
            )
    return parts


def function_response_body(text: str, *, is_error: bool) -> dict[str, str]:
    """A tool result as a ``FunctionResponse.response``: under ``error``,
    Gemini's flag for a call that failed (RFC §6.4, §6.7), or under
    ``result``, the text the same either way. Shared by Gemini and Gemini
    Live, so a result a tool wrote with an ``error`` key of its own is not
    read as a failure."""
    return {"error": text} if is_error else {"result": text}


def _tool_result_contents(types: Any, content: list[Any]) -> list[Any]:
    """Contents replaying a tool-result turn: the responses, then any images.

    A FunctionResponse.response is a JSON Struct — it can't carry image
    bytes, so an image tool result keeps the function response text-only and
    the image is decoded onto a following user Content via ``_image_part``
    (inline bytes the model can actually see). Text results are unchanged.
    A failed result goes under the ``error`` key, Gemini's flag for a call
    that failed (RFC §6.4), its text the same.
    """
    parts = []
    image_parts: list[Any] = []
    for p in content:
        if isinstance(p, AIToolResultPart):
            text, images = p.split_for_message()
            response = function_response_body(text, is_error=p.is_error)
            parts.append(types.Part.from_function_response(name=p.name, response=response))
            image_parts.extend(_image_part(types, img) for img in images)
    contents = [types.Content(role="user", parts=parts)]
    if image_parts:
        contents.append(types.Content(role="user", parts=image_parts))
    return contents


def format_content(
    types: Any,
    content: (
        str | list[AITextPart | AIImagePart | AIToolCallPart | AIToolResultPart | AIThinkingPart]
    ),
) -> list[Any]:
    """Convert content to Gemini Parts."""
    if isinstance(content, str):
        return [types.Part.from_text(text=content)]

    parts = []
    for item in content:
        if isinstance(item, AITextPart):
            parts.append(types.Part.from_text(text=item.text))
        elif isinstance(item, AIImagePart):
            parts.append(_image_part(types, item))
    return parts


def _image_part(types: Any, item: AIImagePart) -> Any:
    """Build a Gemini image Part from an ``AIImagePart``.

    RoomKit carries images as ``data:<media_type>;base64,<data>``
    URIs — the convention the Anthropic and OpenAI providers consume.
    Gemini's ``from_uri`` expects a fetchable file URI (``gs://`` or
    ``https://``); handed a data URI it ships a broken reference and
    the model never sees the image. A data URI goes through the shared
    reader (media type from the header, then the part, then the default;
    payload validated; a malformed one refused before the request leaves)
    and its bytes to ``from_bytes``; a real URI passes through to
    ``from_uri``.
    """
    url = item.url
    if url.startswith("data:"):
        media_type, data = image_part_payload(item, provider="gemini")
        return types.Part.from_bytes(data=data, mime_type=media_type)
    return types.Part.from_uri(
        file_uri=url,
        mime_type=item.mime_type or "image/jpeg",
    )


def build_gen_config(
    types: Any, config: GeminiConfig, context: AIContext, capabilities: Collection[str] = ()
) -> Any:
    """Build Gemini generation config from AIContext.

    *capabilities* are what the model catalogue declares of the model: the
    thinking levels it takes (RFC §6.7).
    """
    gen_config = types.GenerateContentConfig(
        temperature=context.temperature,
        max_output_tokens=context.max_tokens or config.max_tokens,
        # RoomKit runs its own tool loop from the declarations it sends; the
        # SDK's automatic function calling only executes Python callables,
        # which RoomKit never passes, and logs a warning on every call.
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    thinking = thinking_config(types, config, context, capabilities)
    if thinking is not None:
        gen_config.thinking_config = thinking

    if context.system_prompt:
        gen_config.system_instruction = context.system_prompt

    if context.tools:
        func_decls = [
            function_declaration(
                types, name=t.name, description=t.description, parameters=t.parameters
            )
            for t in context.tools
        ]
        gen_config.tools = [types.Tool(function_declarations=func_decls)]

    if context.response_schema is not None:
        gen_config.response_mime_type = "application/json"
        gen_config.response_json_schema = context.response_schema

    return gen_config


def thinking_config(
    types: Any, config: GeminiConfig, context: AIContext, capabilities: Collection[str]
) -> Any | None:
    """Gemini's thinking config for this turn, ``None`` for the model's default.

    The turn states whether the model thinks (:func:`thinking_switch`) and
    how much (``reasoning_effort``); the configured ``thinking_level``
    supplies what it leaves unstated (RFC §6.7). Gemini takes a level or a
    token budget, never both (400). ``include_thoughts=True`` is what streams
    the thought summaries: without it the model reasons, and the reasoning
    never reaches the response.
    """
    budget = context.thinking_budget
    # A negative budget is Gemini's dynamic one (-1): on, the model sizing it.
    dynamic = budget is not None and budget < 0
    switch = True if dynamic else thinking_switch(context, bool(config.thinking_level) or None)
    levels = _levels(config, capabilities)
    if switch is False:
        return _off(types, levels, capabilities)
    level = nearest_level(context.reasoning_effort, levels) or config.thinking_level
    if (
        level is not None
        and level.lower() == "xhigh"
        and not hasattr(types.ThinkingLevel, "XHIGH")
    ):
        # google-genai 3.2 forwards unknown enum values verbatim. Match the
        # spelling in newer SDKs and silence only this known forward-compatible value.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "^XHIGH is not a valid ThinkingLevel$", UserWarning)
            return types.ThinkingConfig(thinking_level="XHIGH", include_thoughts=True)
    if level is not None:
        return types.ThinkingConfig(thinking_level=level, include_thoughts=True)
    if budget:
        return types.ThinkingConfig(thinking_budget=budget, include_thoughts=True)
    if switch:
        # Thinking on, the model sizing it: what turns it on for a model
        # that thinks by default not at all (gemini-3.1-flash-lite).
        return types.ThinkingConfig(thinking_budget=-1, include_thoughts=True)
    return None


def _levels(config: GeminiConfig, capabilities: Collection[str]) -> tuple[str, ...]:
    """The thinking levels the model takes, least to most: from the
    catalogue, or the usual three where a level is configured for a model it
    does not carry (RFC §6.7)."""
    if TAKES_LEVELS not in capabilities and config.thinking_level is None:
        return ()
    lowest = ("minimal",) if TAKES_MINIMAL in capabilities else ()
    highest = ("xhigh",) if TAKES_XHIGH in capabilities else ()
    return (*lowest, "low", "medium", "high", *highest)


def _off(types: Any, levels: tuple[str, ...], capabilities: Collection[str]) -> Any:
    """Reasoning off: a budget of ``0``, as on every other provider, or the
    lowest level for a model that cannot stop reasoning, which answers 400 to
    that budget (``gemini-3.1-pro-preview``, ``gemini-3.5-flash-lite``,
    measured 2026-09-27)."""
    if CANNOT_STOP in capabilities and levels:
        return types.ThinkingConfig(thinking_level=levels[0], include_thoughts=False)
    return types.ThinkingConfig(thinking_budget=0, include_thoughts=False)


def reject_model_turn_tail(contents: list[Any]) -> None:
    """Refuse a request whose history ends with the model speaking.

    Gemini answers a user turn; handed a history ending on a model one it
    replies ``400 "Requests ending with a model turn are not supported."``,
    which reaches the conversation as an opaque provider rejection. The
    cause is upstream — a turn generated with no new input to answer, most
    often concurrent turns on one room each rebuilding a history that ends
    on another's reply. Raised here so the report names that, rather than
    appending a continuation turn the application never wrote: doing so
    would answer a prompt nobody sent and hide the race that produced it.
    """
    tail = 0
    for content in reversed(contents):
        if getattr(content, "role", None) != "model":
            break
        tail += 1
    if not tail:
        return
    raise ProviderError(
        "Gemini requires the request to end with a user turn; the history ends "
        f"with a model turn ({tail} trailing model content(s)). Append the "
        "triggering user message, or drop the trailing model turn, before "
        "generating.",
        retryable=False,
        provider="gemini",
    )
