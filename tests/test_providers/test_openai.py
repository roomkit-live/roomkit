"""SDK configuration and offline catalogue for OpenAI chat."""

from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest

from roomkit import AIChannel, ChannelCategory, EventType, InboundMessage, RoomKit, TextContent
from roomkit.providers.ai.base import (
    AITool,
)
from roomkit.providers.ai.openai_dialect import ThinkTagParser, extract_think_tags
from roomkit.providers.openai import OpenAIAIProvider
from roomkit.providers.openai.config import OpenAIConfig
from tests.test_framework import SimpleChannel


def _config(**overrides: Any) -> OpenAIConfig:
    defaults: dict[str, Any] = {"api_key": "sk-test-key", "model": "gpt-5.6-sol"}
    defaults.update(overrides)
    return OpenAIConfig(**defaults)


class TestOpenAIAIProvider:
    @pytest.mark.parametrize("model", ["gpt-5.6-sol", "gpt-6-astra"])
    def test_config_defaults(self, model: str) -> None:
        cfg = _config(model=model)
        assert cfg.model == model
        assert cfg.max_tokens == 1024
        assert cfg.base_url is None
        assert cfg.use_max_completion_tokens is True
        assert cfg.supports_custom_temperature is False


class TestThinkTagParser:
    """Unit tests for the streaming <think> tag parser."""

    def test_no_tags(self) -> None:
        parser = ThinkTagParser()
        result = parser.feed("hello world")
        assert result == [("text", "hello world")]
        assert parser.flush() == []

    def test_complete_tag_single_chunk(self) -> None:
        parser = ThinkTagParser()
        result = parser.feed("<think>reasoning</think>answer")
        assert result == [("thinking", "reasoning"), ("text", "answer")]

    def test_empty_think_block(self) -> None:
        parser = ThinkTagParser()
        result = parser.feed("<think></think>answer")
        assert result == [("text", "answer")]

    def test_multiple_small_chunks(self) -> None:
        parser = ThinkTagParser()
        all_results = []
        for char in "<think>abc</think>xyz":
            all_results.extend(parser.feed(char))
        all_results.extend(parser.flush())

        thinking = "".join(s for k, s in all_results if k == "thinking")
        text = "".join(s for k, s in all_results if k == "text")
        assert thinking == "abc"
        assert text == "xyz"

    @pytest.mark.parametrize(
        ("chunks", "reasoning", "answer"),
        [
            pytest.param(
                ["The parser reads the <think> tag at the start. Everything after is lost."],
                None,
                "The parser reads the <think> tag at the start. Everything after is lost.",
                id="a-tag-the-answer-writes",
            ),
            pytest.param(["<think>weighing"], "weighing", "", id="an-open-block-alone"),
            pytest.param(["<think>a</think>answer"], "a", "answer", id="a-block-at-the-start"),
            pytest.param(
                [" \t\r\n<think>a</think>answer"],
                "a",
                " \t\r\nanswer",
                id="whitespace-before-the-block",
            ),
            pytest.param(
                ["\n", "<th", "ink>a</think>b"], "a", "\nb", id="whitespace-then-a-split-tag"
            ),
            pytest.param(
                ["<thinking>x</thinking>y"],
                None,
                "<thinking>x</thinking>y",
                id="another-tag-at-the-start",
            ),
            pytest.param(
                ["\N{ZERO WIDTH NO-BREAK SPACE}<think>a</think>answer"],
                None,
                "\N{ZERO WIDTH NO-BREAK SPACE}<think>a</think>answer",
                id="a-bom-before-the-block",
            ),
            pytest.param(
                ["\N{NO-BREAK SPACE}<think>a</think>answer"],
                None,
                "\N{NO-BREAK SPACE}<think>a</think>answer",
                id="another-space-before-the-block",
            ),
            pytest.param(
                ["<thi", "nk>a</th", "ink>answer"], "a", "answer", id="a-tag-split-at-the-start"
            ),
            pytest.param(
                ["The parser reads the <thi", "nk> tag."],
                None,
                "The parser reads the <think> tag.",
                id="a-tag-split-in-the-answer",
            ),
            pytest.param(
                ["<think>a</think>answer <think>b</think> more"],
                "a",
                "answer <think>b</think> more",
                id="a-second-block-after-the-answer",
            ),
            pytest.param(
                ["<think>a</think><think>b</think>answer"],
                "a",
                "<think>b</think>answer",
                id="a-second-block-right-after-the-first",
            ),
            pytest.param(
                ["<think>a</think>\n\n<think>b</think>answer"],
                "a",
                "\n\n<think>b</think>answer",
                id="a-second-block-after-whitespace",
            ),
        ],
    )
    def test_where_a_think_tag_stands(
        self, chunks: list[str], reasoning: str | None, answer: str
    ) -> None:
        """What one generation's ``<think>`` tags read as, by where they
        stand: streamed in *chunks* and read whole alike (RMK-1327)."""
        parser = ThinkTagParser()
        segments = [s for chunk in chunks for s in parser.feed(chunk)] + parser.flush()
        thinking = "".join(s for k, s in segments if k == "thinking")
        said = "".join(s for k, s in segments if k == "text")

        assert (thinking or None, said) == (reasoning, answer)
        assert extract_think_tags("".join(chunks)) == (reasoning, answer)

    def test_a_start_that_cannot_be_the_tag_streams_at_once(self) -> None:
        """Only a start that may still become ``<think>`` waits (RMK-1327)."""
        parser = ThinkTagParser()

        assert parser.feed("<") == []
        assert parser.feed("b") == [("text", "<b")]
        assert parser.feed(">bold <") == [("text", ">bold <")]


class TestExtractThinkTags:
    """Unit tests for the non-streaming <think> tag extraction."""

    def test_no_tags(self) -> None:
        thinking, text = extract_think_tags("plain response")
        assert thinking is None
        assert text == "plain response"

    def test_basic_extraction(self) -> None:
        thinking, text = extract_think_tags("<think>Let me think</think>The answer is 42.")
        assert thinking == "Let me think"
        assert text == "The answer is 42."

    def test_multiline_thinking(self) -> None:
        thinking, text = extract_think_tags("<think>Step 1: analyze\nStep 2: solve</think>Done.")
        assert thinking == "Step 1: analyze\nStep 2: solve"
        assert text == "Done."

    def test_empty_think_block(self) -> None:
        thinking, text = extract_think_tags("<think></think>answer")
        assert thinking is None
        assert text == "answer"

    def test_a_response_reads_as_its_stream_reads(self) -> None:
        """What the parser hands a stream, spaces included (RFC §6.4)."""
        thinking, text = extract_think_tags("<think>  \n  </think>answer")
        assert thinking == "  \n  "
        assert text == "answer"

        thinking, text = extract_think_tags("<think> weighing it \n</think>\n\nThe answer.  ")
        assert thinking == " weighing it \n"
        assert text == "\n\nThe answer.  "


_LOOKUP = AITool(name="lookup", description="Look it up.")


def _completion_stream(*deltas: dict[str, Any], finish: str) -> bytes:
    """A Chat Completions stream whose chunks carry *deltas*, then *finish*."""
    choices = [{"index": 0, "delta": delta, "finish_reason": None} for delta in deltas]
    choices.append({"index": 0, "delta": {}, "finish_reason": finish})
    head = {"id": "chatcmpl-0", "object": "chat.completion.chunk", "created": 0, "model": "m"}
    lines = [f"data: {json.dumps({**head, 'choices': [choice]})}\n\n" for choice in choices]
    return "".join([*lines, "data: [DONE]\n\n"]).encode()


class _Server:
    """An OpenAI-compatible server answering each request with the next of
    *streams*, keeping each request's body."""

    def __init__(self, *streams: bytes) -> None:
        self._streams = list(streams)
        self.requests: list[dict[str, Any]] = []
        self.transport = httpx2.MockTransport(self._answer)

    def _answer(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        headers = {"content-type": "text/event-stream"}
        return httpx2.Response(200, headers=headers, content=self._streams.pop(0))


async def _lookup(name: str, arguments: dict[str, Any]) -> str:
    return "sunny"


async def _room_turns(server: _Server, *said: str) -> list[str]:
    """Each of *said* in turn in a room whose agent runs the OpenAI provider
    on *server*'s wire: what the room stored of the agent's messages."""
    config = OpenAIConfig(api_key="k", model="m", base_url="http://wire.test/v1")
    provider = OpenAIAIProvider(config, transport=server.transport)
    kit = RoomKit()
    kit.register_channel(SimpleChannel("user"))
    kit.register_channel(AIChannel("ai", provider=provider, tool_handler=_lookup, tools=[_LOOKUP]))
    try:
        await kit.create_room(room_id="room")
        await kit.attach_channel("room", "user")
        await kit.attach_channel("room", "ai", category=ChannelCategory.INTELLIGENCE)
        for text in said:
            message = InboundMessage(
                channel_id="user", sender_id="u", content=TextContent(body=text)
            )
            await kit.process_inbound(message, room_id="room")
        events = await kit.store.list_events("room")
    finally:
        await kit.close()
    return [
        event.content.body
        for event in events
        if event.source.channel_id == "ai"
        and event.type == EventType.MESSAGE
        and isinstance(event.content, TextContent)
    ]


class TestThinkTagsInARoom:
    """A model's ``<think>`` tags as an integrator meets them: the OpenAI
    provider on a server's wire, under an AI channel, in a room (RMK-1327)."""

    async def test_each_round_of_a_tool_loop_reads_its_own_start(self) -> None:
        call = {"index": 0, "id": "c1", "type": "function"}
        call["function"] = {"name": "lookup", "arguments": "{}"}
        server = _Server(
            _completion_stream(
                {"content": "<think>WHY-1</think>"}, {"tool_calls": [call]}, finish="tool_calls"
            ),
            _completion_stream({"content": "<think>WHY-2</think>Sunny."}, finish="stop"),
        )

        stored = await _room_turns(server, "weather?")

        assert stored == ["Sunny."]
        replayed = json.dumps(server.requests[1]["messages"])
        assert "WHY-1" not in replayed
        assert "<think>" not in replayed

    async def test_a_think_tag_the_answer_writes_is_stored_and_sent_back(self) -> None:
        """The card's answer: what follows the tag is neither lost to the
        room nor to the next turn's request."""
        # The tag split across two chunks, as a stream may cut it.
        head, tail = "The parser reads the <thi", "nk> tag at the start. Everything after is lost."
        said = head + tail
        server = _Server(
            _completion_stream({"content": head}, {"content": tail}, finish="stop"),
            _completion_stream({"content": "Yes."}, finish="stop"),
        )

        stored = await _room_turns(server, "how does it read?", "really?")

        assert stored == [said, "Yes."]
        sent_back = [m for m in server.requests[1]["messages"] if m["role"] == "assistant"]
        assert [m["content"] for m in sent_back] == [said]
