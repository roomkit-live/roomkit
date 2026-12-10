"""OpenAI's Responses API, its bearer token from a host's renewable source.

A host whose users sign in to their own account holds tokens that expire and
are renewed, not a key fixed at startup. Shows:
- OpenAIConfig(api="responses"): stateless, streamed requests to
  ``/responses`` (``store: false``), the answer's output items sent back
  within the tool loop, the calls released by the answer's terminal event only
- OpenAIConfig(token_source=...): an async callable asked before each request
  and each try, its token sent in place of the key (none is needed)
- a source that cannot give a token: the request is refused before it is sent,
  in the source's own words, and the provider never falls back to a key
- a failure that repeats a token: the token is replaced by ``[***]``

Runs without a key: a MockTransport stands in for the endpoint.

Run with:
    uv run python examples/openai_responses_token_source.py
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx2
from shared import setup_logging

from roomkit import AIChannel, ChannelCategory, InboundMessage, RoomKit, TextContent
from roomkit.channels import WebSocketChannel
from roomkit.providers.ai import AIContext, AIMessage, AITool, ProviderError
from roomkit.providers.openai import OpenAIAIProvider, OpenAIConfig

logger = setup_logging("openai_responses_token_source")

LOOKUP = AITool(
    name="lookup_order",
    description="Find an order by its number",
    parameters={"type": "object", "properties": {"order": {"type": "string"}}},
)


class Account:
    """The host's sign-in: a token renewed when it expires, or none once the
    user signed out."""

    def __init__(self) -> None:
        self.renewals = 0
        self.signed_in = True

    async def token(self) -> str:
        if not self.signed_in:
            raise ProviderError("the provider account must sign in again")
        self.renewals += 1
        return f"user-token-{self.renewals:04d}"


def stream(*events: dict[str, Any]) -> httpx2.Response:
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    return httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})


def completed(*output: dict[str, Any]) -> dict[str, Any]:
    response = {"status": "completed", "model": "gpt-6.2-sol", "output": list(output)}
    return {"type": "response.completed", "response": response}


REASONING = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque"}
CALL = {
    "type": "function_call",
    "id": "fc_1",
    "call_id": "call_1",
    "name": "lookup_order",
    "arguments": '{"order": "42"}',
}
SAID = {
    "type": "message",
    "role": "assistant",
    "content": [{"type": "output_text", "text": "Order 42 shipped today."}],
}


def endpoint(request: httpx2.Request) -> httpx2.Response:
    """A Responses endpoint: a call first, then the answer once it has the
    result; a request that sends back an expired token is told so."""
    body = json.loads(request.content)
    token = request.headers["authorization"].removeprefix("Bearer ")
    logger.info(
        "%s with the token ending %s, store=%s, %d input item(s)",
        request.url.path,
        token[-4:],
        body["store"],
        len(body["input"]),
    )
    if body["input"][-1].get("type") == "function_call_output":
        return stream(
            {"type": "response.output_text.delta", "delta": "Order 42 "}, completed(SAID)
        )
    if "expired" in body["input"][-1].get("content", ""):
        error = {"code": "invalid_token", "message": f"token {token} has expired"}
        return stream(
            {"type": "response.failed", "response": {"status": "failed", "error": error}}
        )
    return stream(completed(REASONING, CALL))


async def lookup(name: str, arguments: dict[str, Any]) -> str:
    return json.dumps({"order": arguments.get("order"), "status": "shipped"})


async def main() -> None:
    account = Account()
    config = OpenAIConfig(
        model="gpt-6.2-sol",
        api="responses",
        token_source=account.token,
        reasoning_effort="low",
    )
    provider = OpenAIAIProvider(config, transport=httpx2.MockTransport(endpoint))

    async with RoomKit() as kit:
        kit.register_channel(WebSocketChannel("ws"))
        kit.register_channel(AIChannel("ai", provider=provider, tool_handler=lookup))
        await kit.create_room(room_id="support")
        await kit.attach_channel("support", "ws")
        await kit.attach_channel(
            "support",
            "ai",
            category=ChannelCategory.INTELLIGENCE,
            metadata={"tools": [LOOKUP.model_dump()]},
        )
        # Two requests, each with a token of its own: the call, then the answer.
        await kit.process_inbound(
            InboundMessage(
                channel_id="ws", sender_id="user", content=TextContent(body="Order 42?")
            )
        )
        for event in await kit.store.list_events("support"):
            if isinstance(event.content, TextContent) and event.source.channel_id == "ai":
                logger.info("The assistant said: %s", event.content.body)

    context = AIContext(messages=[AIMessage(role="user", content="Say expired")])
    try:
        await provider.generate(context)
    except ProviderError as exc:
        logger.info("A failure that repeated the token: %s", exc)

    account.signed_in = False
    try:
        await provider.generate(context)
    except ProviderError as exc:
        logger.info("Signed out, nothing sent (before_request=%s): %s", exc.before_request, exc)
    finally:
        await provider.close()
    logger.info("The source gave %d token(s)", account.renewals)


if __name__ == "__main__":
    asyncio.run(main())
