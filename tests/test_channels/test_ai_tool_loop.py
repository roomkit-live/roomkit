"""Tests for AIChannel tool loop: timeout, warning, parallel execution, truncation."""

from __future__ import annotations

import asyncio
import json
import logging
from unittest.mock import AsyncMock, patch

import pytest

from roomkit.channels.ai import AIChannel
from roomkit.models.streaming import LoopEndMarker
from roomkit.providers.ai.base import (
    AIContext,
    AIMessage,
    AIResponse,
    AIToolCall,
    ProviderError,
)
from roomkit.providers.ai.mock import MockAIProvider
from tests.tool_loop_modes import run_tool_loop


def _tool_response(content: str = "", tool_name: str = "search") -> AIResponse:
    """Create an AIResponse with a single tool call."""
    return AIResponse(
        content=content,
        tool_calls=[AIToolCall(id="tc1", name=tool_name, arguments={"q": "test"})],
    )


def _final_response(content: str = "Done") -> AIResponse:
    """Create a final AIResponse with no tool calls."""
    return AIResponse(content=content, tool_calls=[])


class TestToolLoopTimeout:
    async def test_loop_stops_at_deadline(self, streaming: bool) -> None:
        """Tool loop breaks when timeout is exceeded."""
        max_rounds = 200
        provider = MockAIProvider(ai_responses=[_tool_response()] * max_rounds)
        handler = AsyncMock(return_value="ok")
        ch = AIChannel(
            "ai1",
            provider=provider,
            tool_handler=handler,
            max_tool_rounds=max_rounds,
            tool_loop_timeout_seconds=0.05,
        )

        # Patch event loop time so it jumps past the deadline after first round
        original_time = asyncio.get_running_loop().time
        time_call_count = 0

        def advancing_time() -> float:
            nonlocal time_call_count
            time_call_count += 1
            if time_call_count <= 1:
                return original_time()
            # After first call, return a time well past the deadline
            return original_time() + 1000

        context = AIContext(messages=[AIMessage(role="user", content="go")])
        with patch.object(asyncio.get_running_loop(), "time", advancing_time):
            await run_tool_loop(ch, context)

        # Timeout must have stopped the loop — far fewer than max_tool_rounds
        assert handler.call_count < max_rounds
        assert handler.call_count <= 2

    async def test_no_timeout_when_none(self, streaming: bool) -> None:
        """Tool loop runs without timeout when tool_loop_timeout_seconds is None."""
        responses = [_tool_response(), _tool_response(), _final_response()]
        provider = MockAIProvider(ai_responses=responses)
        handler = AsyncMock(return_value="ok")
        ch = AIChannel(
            "ai1",
            provider=provider,
            tool_handler=handler,
            max_tool_rounds=200,
            tool_loop_timeout_seconds=None,
        )

        context = AIContext(messages=[AIMessage(role="user", content="go")])
        run = await run_tool_loop(ch, context)

        assert run.text == "Done"
        assert handler.call_count == 2

    async def test_timeout_before_any_tool_response(self, streaming: bool) -> None:
        """Timeout fires on first round — loop returns partial with no tool results."""
        max_rounds = 200
        provider = MockAIProvider(ai_responses=[_tool_response()] * max_rounds)
        handler = AsyncMock(return_value="ok")
        ch = AIChannel(
            "ai1",
            provider=provider,
            tool_handler=handler,
            max_tool_rounds=max_rounds,
            tool_loop_timeout_seconds=0.001,
        )

        # Past the deadline once the first round was asked of the model, however
        # many times the event loop itself reads the clock before.
        original_time = asyncio.get_running_loop().time

        def already_expired() -> float:
            return original_time() + (99999 if provider.calls else 0)

        context = AIContext(messages=[AIMessage(role="user", content="go")])
        with patch.object(asyncio.get_running_loop(), "time", already_expired):
            run = await run_tool_loop(ch, context)

        # At most 1 round completes (the one in-flight when timeout is checked)
        assert handler.call_count <= 1
        assert run.reason == "timeout"

    async def test_loop_completes_current_round_before_timeout(self, streaming: bool) -> None:
        """Timeout check happens after round finishes, not mid-tool-execution."""
        call_count = 0

        async def slow_handler(name: str, args: dict) -> str:
            nonlocal call_count
            call_count += 1
            return "result"

        # First generate → tool call, second → final
        responses = [_tool_response(), _final_response()]
        provider = MockAIProvider(ai_responses=responses)
        ch = AIChannel(
            "ai1",
            provider=provider,
            tool_handler=slow_handler,
            max_tool_rounds=200,
            tool_loop_timeout_seconds=10.0,  # won't fire
        )

        context = AIContext(messages=[AIMessage(role="user", content="go")])
        run = await run_tool_loop(ch, context)

        assert call_count == 1
        assert run.text == "Done"


class TestToolLoopWarning:
    async def test_soft_warning_at_configured_round(
        self, caplog: pytest.LogCaptureFixture, streaming: bool
    ) -> None:
        """Warning is logged at tool_loop_warn_after rounds."""
        warn_after = 3
        responses = [_tool_response()] * (warn_after + 1) + [_final_response()]
        provider = MockAIProvider(ai_responses=responses)
        handler = AsyncMock(return_value="ok")
        ch = AIChannel(
            "ai1",
            provider=provider,
            tool_handler=handler,
            max_tool_rounds=200,
            tool_loop_timeout_seconds=None,
            tool_loop_warn_after=warn_after,
        )

        context = AIContext(messages=[AIMessage(role="user", content="go")])
        with caplog.at_level(logging.WARNING, logger="roomkit.channels.ai"):
            await run_tool_loop(ch, context)

        warning_msgs = [r.message for r in caplog.records if r.levelno == logging.WARNING]
        assert any(
            f"reached {warn_after} tool rounds, still running" in m for m in warning_msgs
        ), f"Expected exact warning format, got: {warning_msgs}"

    async def test_no_warning_below_threshold(
        self, caplog: pytest.LogCaptureFixture, streaming: bool
    ) -> None:
        """No warning when loop finishes before warn_after."""
        responses = [_tool_response(), _final_response()]
        provider = MockAIProvider(ai_responses=responses)
        handler = AsyncMock(return_value="ok")
        ch = AIChannel(
            "ai1",
            provider=provider,
            tool_handler=handler,
            max_tool_rounds=200,
            tool_loop_timeout_seconds=None,
            tool_loop_warn_after=50,
        )

        context = AIContext(messages=[AIMessage(role="user", content="go")])
        with caplog.at_level(logging.WARNING, logger="roomkit.channels.ai"):
            await run_tool_loop(ch, context)

        warning_msgs = [r.message for r in caplog.records if r.levelno == logging.WARNING]
        assert not any("still running" in m for m in warning_msgs)

    async def test_hard_cap_terminates_loop(self, streaming: bool) -> None:
        """Loop stops at max_tool_rounds even if model keeps requesting tools."""
        max_rounds = 3
        # Distinct arguments per round: identical repeats would trip the
        # anti-loop repeat guard before the round cap under test is reached.
        provider = MockAIProvider(
            ai_responses=[
                AIResponse(
                    content="",
                    tool_calls=[
                        AIToolCall(id=f"tc{i}", name="search", arguments={"q": f"test {i}"})
                    ],
                )
                for i in range(max_rounds + 5)
            ]
        )
        handler = AsyncMock(return_value="ok")
        ch = AIChannel(
            "ai1",
            provider=provider,
            tool_handler=handler,
            max_tool_rounds=max_rounds,
            tool_loop_timeout_seconds=None,
        )

        context = AIContext(messages=[AIMessage(role="user", content="go")])
        await run_tool_loop(ch, context)

        assert handler.call_count == max_rounds


class TestParallelToolExecution:
    async def test_tools_run_concurrently(self, streaming: bool) -> None:
        """Multiple tool calls in a single round interleave execution."""
        execution_order: list[str] = []

        async def handler(name: str, args: dict) -> str:
            execution_order.append(f"start:{name}")
            # Yield control — if sequential, all starts would come before
            # any ends. With gather, starts interleave with ends.
            await asyncio.sleep(0)
            execution_order.append(f"end:{name}")
            return f"result:{name}"

        multi_tool_response = AIResponse(
            content="",
            tool_calls=[
                AIToolCall(id="tc1", name="tool_a", arguments={}),
                AIToolCall(id="tc2", name="tool_b", arguments={}),
            ],
        )
        provider = MockAIProvider(ai_responses=[multi_tool_response, _final_response()])
        ch = AIChannel(
            "ai1",
            provider=provider,
            tool_handler=handler,
            max_tool_rounds=200,
            tool_loop_timeout_seconds=None,
        )

        context = AIContext(messages=[AIMessage(role="user", content="go")])
        run = await run_tool_loop(ch, context)

        assert run.text == "Done"
        assert len(execution_order) == 4
        # With asyncio.gather + sleep(0), both starts happen before ends
        # because gather launches all coroutines, they each hit sleep(0)
        # and yield, then they each complete.
        assert execution_order[0].startswith("start:")
        assert execution_order[1].startswith("start:")
        assert execution_order[2].startswith("end:")
        assert execution_order[3].startswith("end:")

    async def test_tool_failure_isolation(self, streaming: bool) -> None:
        """One tool failing doesn't prevent others from completing."""

        async def handler(name: str, args: dict) -> str:
            if name == "bad_tool":
                raise ValueError("Tool exploded")
            return "ok"

        multi_tool_response = AIResponse(
            content="",
            tool_calls=[
                AIToolCall(id="tc1", name="good_tool", arguments={}),
                AIToolCall(id="tc2", name="bad_tool", arguments={}),
            ],
        )
        provider = MockAIProvider(ai_responses=[multi_tool_response, _final_response()])
        ch = AIChannel(
            "ai1",
            provider=provider,
            tool_handler=handler,
            max_tool_rounds=200,
            tool_loop_timeout_seconds=None,
        )

        context = AIContext(messages=[AIMessage(role="user", content="go")])
        await run_tool_loop(ch, context)

        # Messages: [0]=user "go", [1]=assistant (tool calls), [2]=tool (results)
        assert context.messages[1].role == "assistant"
        tool_msg = context.messages[2]
        assert tool_msg.role == "tool"
        results = tool_msg.content
        assert len(results) == 2
        # Good tool succeeds
        assert results[0].name == "good_tool"
        assert results[0].result == "ok"
        # Bad tool has error message
        assert results[1].name == "bad_tool"
        assert "Tool 'bad_tool' failed (ValueError)" in results[1].result
        # The exception's message never reaches the model (RMK-295).
        assert "Tool exploded" not in results[1].result


class TestToolResultTruncation:
    def test_small_result_unchanged(self) -> None:
        """Results under the eviction threshold are not modified."""
        provider = MockAIProvider()
        ch = AIChannel("ai1", provider=provider, evict_threshold_tokens=5000)
        result = "short result"
        assert ch._maybe_truncate_result(result) == result

    def test_large_result_evicted(self) -> None:
        """Results over the threshold are evicted with a preview."""
        provider = MockAIProvider()
        ch = AIChannel("ai1", provider=provider, evict_threshold_tokens=100)
        # ~250 tokens, well over 100 threshold
        large = "\n".join(f"line {i}" for i in range(200))
        evicted = ch._maybe_truncate_result(large, "tc1")

        assert len(evicted) < len(large)
        assert "evicted_tc1" in evicted
        assert "Preview:" in evicted
        # Full result stored for re-reading, under the room scope of the
        # call site (no tool loop here → fallback scope "").
        assert ch._eviction._store.get(("", "evicted_tc1")) == large

    def test_result_at_exact_limit_unchanged(self) -> None:
        """Result at the token threshold is not evicted."""
        provider = MockAIProvider()
        ch = AIChannel("ai1", provider=provider, evict_threshold_tokens=5000)
        # estimate_tokens = len // 4 + 1, so for 5000 tokens: (5000-1)*4 = 19_996 chars
        chars = (5000 - 1) * 4
        result = "x" * chars
        assert ch._maybe_truncate_result(result) == result


class TestEvictedResultReading:
    def test_single_line_json_paginates(self) -> None:
        """A single-line JSON result splits into size-bounded pages instead of
        coming back whole (line-based slicing returned the entire line)."""
        provider = MockAIProvider()
        # Above the page envelope's 512 chars: pages of 288 chars, a score of them.
        ch = AIChannel("ai1", provider=provider, evict_threshold_tokens=400)
        large = json.dumps(
            {"emails": [{"id": f"msg-{i}", "subject": "x" * 40} for i in range(80)]}
        )
        assert "\n" not in large
        ch._maybe_truncate_result(large, "tc1")

        eviction = ch._eviction
        pages = []
        offset = 0
        while True:
            out = json.loads(eviction.handle_read({"result_id": "evicted_tc1", "offset": offset}))
            pages.append(out["content"])
            if not out["has_more"]:
                assert out["next_offset"] is None
                break
            offset = out["next_offset"]
        # Whole payload is reachable (pages join with injected newlines)
        assert "".join(pages) == large
        assert len(pages) > 1

    def test_read_output_never_reevicted(self) -> None:
        """The page returned by read_stored_result must stay under the
        eviction threshold — otherwise it gets re-stored under a new id and
        the agent chases evicted results forever."""
        provider = MockAIProvider()
        ch = AIChannel("ai1", provider=provider, evict_threshold_tokens=100)
        # Heavy on quotes: worst-case JSON escaping inflation
        large = json.dumps({"k": '"' * 3000})
        ch._maybe_truncate_result(large, "tc1")

        out = ch._eviction.handle_read({"result_id": "evicted_tc1"})
        assert ch._maybe_truncate_result(out, "tc2") == out

    def test_multiline_pagination_keeps_line_semantics(self) -> None:
        """Short multi-line results still paginate line by line."""
        provider = MockAIProvider()
        ch = AIChannel("ai1", provider=provider, evict_threshold_tokens=5000)
        large = "\n".join(f"line {i} " + "x" * 50 for i in range(500))
        ch._maybe_truncate_result(large, "tc1")

        out = json.loads(
            ch._eviction.handle_read({"result_id": "evicted_tc1", "offset": 10, "limit": 5})
        )
        assert out["content"] == "\n".join(f"line {i} " + "x" * 50 for i in range(10, 15))
        assert out["lines_returned"] == 5
        assert out["total_lines"] == 500
        assert out["has_more"] is True
        assert out["next_offset"] == 15

    def test_advertised_default_limit_is_the_one_applied(self) -> None:
        """The tool schema tells the model the line limit it gets when it
        omits one; the handler must apply that same limit."""
        provider = MockAIProvider()
        ch = AIChannel("ai1", provider=provider, evict_threshold_tokens=5000)
        large = "\n".join("a" for _ in range(30_000))
        ch._maybe_truncate_result(large, "tc1")

        out = json.loads(ch._eviction.handle_read({"result_id": "evicted_tc1"}))
        schema = ch._eviction.tool_definition().parameters["properties"]["limit"]
        assert out["lines_returned"] == schema["default"]

    def test_partial_page_carries_explicit_warning_final_page_does_not(self) -> None:
        """A partial page must warn in prose — small models skip the bare
        pagination fields and conclude absence from one page; the final page
        must NOT warn (a spurious warning would send the model looping)."""
        provider = MockAIProvider()
        ch = AIChannel("ai1", provider=provider, evict_threshold_tokens=5000)
        large = "\n".join(f"line {i} " + "x" * 50 for i in range(500))
        ch._maybe_truncate_result(large, "tc1")

        partial = json.loads(
            ch._eviction.handle_read({"result_id": "evicted_tc1", "offset": 0, "limit": 5})
        )
        assert "Never conclude" in partial["warning"]
        assert "offset=5" in partial["warning"]

        final = json.loads(
            ch._eviction.handle_read({"result_id": "evicted_tc1", "offset": 495, "limit": 5})
        )
        assert final["has_more"] is False
        assert "warning" not in final


class TestContextOverflowRecovery:
    async def test_overflow_triggers_compaction(self, streaming: bool) -> None:
        """Context overflow error triggers compaction and retry."""
        call_count = 0

        async def generate_with_overflow(context: AIContext) -> AIResponse:
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise ProviderError("context length exceeded", retryable=True, status_code=400)
            if call_count == 3:
                return _final_response("Recovered")
            return _tool_response()

        provider = MockAIProvider()
        provider.generate = generate_with_overflow  # type: ignore[assignment]
        handler = AsyncMock(return_value="ok")
        ch = AIChannel(
            "ai1",
            provider=provider,
            tool_handler=handler,
            max_tool_rounds=200,
            tool_loop_timeout_seconds=None,
        )

        context = AIContext(
            messages=[AIMessage(role="user", content=f"msg{i}") for i in range(10)]
        )
        run = await run_tool_loop(ch, context)

        assert run.text == "Recovered"
        assert call_count == 3

    async def test_non_overflow_error_returns_partial(self) -> None:
        """A non-overflow error after a round keeps the round that ran and ends
        the turn on ``error``, then raises (RFC §6.4)."""
        call_count = 0

        async def generate_failing(context: AIContext) -> AIResponse:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return _tool_response("Thinking...")
            raise ProviderError("Internal server error", retryable=False, status_code=500)

        provider = MockAIProvider()
        provider.generate = generate_failing  # type: ignore[assignment]
        handler = AsyncMock(return_value="ok")
        ch = AIChannel(
            "ai1",
            provider=provider,
            tool_handler=handler,
            max_tool_rounds=200,
            tool_loop_timeout_seconds=None,
        )

        context = AIContext(messages=[AIMessage(role="user", content="go")])
        said: list[str] = []
        end: LoopEndMarker | None = None
        with pytest.raises(ProviderError, match="Internal server error"):
            async for delta in ch._run_streaming_tool_loop(context):
                if isinstance(delta, str):
                    said.append(delta)
                elif isinstance(delta, LoopEndMarker):
                    end = delta

        # The round's text survives as its own segment, said once, and the
        # provider's own error string, which carries API detail, is no text
        # of the turn (RFC §6.4).
        assert "".join(said) == "Thinking..."
        assert end is not None and end.reason == "error"

    @staticmethod
    def _overflowing_channel(tool_handler: AsyncMock | None = None) -> AIChannel:
        """A first round, then an overflow compaction does not cure."""
        call_count = 0

        async def always_overflow(context: AIContext) -> AIResponse:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return _tool_response()
            # Even after compaction, still overflows
            raise ProviderError("context length exceeded", retryable=True, status_code=400)

        provider = MockAIProvider()
        provider.generate = always_overflow  # type: ignore[assignment]
        return AIChannel(
            "ai1",
            provider=provider,
            tool_handler=tool_handler or AsyncMock(return_value="ok"),
            max_tool_rounds=200,
            tool_loop_timeout_seconds=None,
        )

    @staticmethod
    def _long_context() -> AIContext:
        # Enough messages for compaction to work, but the next generation
        # still overflows.
        return AIContext(messages=[AIMessage(role="user", content=f"msg{i}") for i in range(10)])

    async def test_compaction_still_overflowing_raises_out_of_the_turn(self) -> None:
        """After a round, an overflow compaction does not cure interrupts the
        turn: the round is out already, and the overflow raises (RFC §6.4)."""
        handler = AsyncMock(return_value="ok")
        channel, context = self._overflowing_channel(handler), self._long_context()

        with pytest.raises(ProviderError, match="context length exceeded"):
            await run_tool_loop(channel, context)
        handler.assert_awaited_once()

    def test_is_context_overflow_matches_known_patterns(self) -> None:
        """_is_context_overflow detects known error messages."""
        patterns = [
            "context length exceeded",
            "maximum context length is 200000",
            "token limit reached",
            "too many tokens in the request",
            "prompt is too long for model",
        ]
        for pattern in patterns:
            exc = ProviderError(pattern, retryable=True)
            assert AIChannel._is_context_overflow(exc), f"Should match: {pattern}"

    def test_is_context_overflow_rejects_unrelated_errors(self) -> None:
        """_is_context_overflow does not match unrelated errors."""
        exc = ProviderError("Invalid API key", retryable=False)
        assert not AIChannel._is_context_overflow(exc)
        # "Request too large" is OpenAI's tokens-per-minute rate limit — a
        # retryable 429, not an overflow to compact for.
        exc = ProviderError("Request too large for gpt-4o on tokens per min (TPM)")
        assert not AIChannel._is_context_overflow(exc)

    async def test_compact_context_splits_messages(self) -> None:
        """_compact_context splits messages and creates summary."""
        provider = MockAIProvider()
        ch = AIChannel("ai1", provider=provider)

        messages = [AIMessage(role="user", content=f"msg{i}") for i in range(10)]
        context = AIContext(messages=messages)
        compacted = await ch._compact_context(context)

        # First message is the summary
        assert compacted.messages[0].role == "user"
        assert "[Context compacted" in compacted.messages[0].content
        # Summary includes content from old messages
        assert "msg0" in compacted.messages[0].content
        # The recent half kept, the summary joined to its first user message
        # rather than a second user message in a row
        assert len(compacted.messages) == 5
        assert compacted.messages[0].content.endswith("\n\nmsg5")
        assert compacted.messages[-1].content == "msg9"

    async def test_compact_context_raises_when_too_few_messages(self) -> None:
        """_compact_context raises when <= 4 messages."""
        provider = MockAIProvider()
        ch = AIChannel("ai1", provider=provider)

        messages = [AIMessage(role="user", content="m")] * 3
        context = AIContext(messages=messages)
        with pytest.raises(ProviderError, match="cannot compact further"):
            await ch._compact_context(context)


class TestToolLoopContextAccumulation:
    async def test_tool_results_appear_in_context_for_next_round(self, streaming: bool) -> None:
        """Each round's tool results are appended to context, visible to next generate."""
        contexts_seen: list[int] = []

        async def tracking_generate(context: AIContext) -> AIResponse:
            # Record how many messages the provider sees on each call
            contexts_seen.append(len(context.messages))
            if len(contexts_seen) == 1:
                return _tool_response(content="round1")
            if len(contexts_seen) == 2:
                return _tool_response(content="round2")
            return _final_response("Done")

        provider = MockAIProvider()
        provider.generate = tracking_generate  # type: ignore[assignment]
        handler = AsyncMock(return_value="tool result")
        ch = AIChannel(
            "ai1",
            provider=provider,
            tool_handler=handler,
            max_tool_rounds=200,
            tool_loop_timeout_seconds=None,
        )

        context = AIContext(messages=[AIMessage(role="user", content="go")])
        run = await run_tool_loop(ch, context)

        assert run.text == "Done"
        # First call: 1 message (user "go")
        assert contexts_seen[0] == 1
        # Second call: 1 + 2 = 3 (user + assistant[tool_calls] + tool[results])
        assert contexts_seen[1] == 3
        # Third call: 3 + 2 = 5 (prev + assistant[tool_calls] + tool[results])
        assert contexts_seen[2] == 5
        # Final context has all messages
        assert len(context.messages) == 5
        assert context.messages[1].role == "assistant"
        assert context.messages[2].role == "tool"
        assert context.messages[3].role == "assistant"
        assert context.messages[4].role == "tool"

    async def test_tool_results_content_matches_handler_output(self, streaming: bool) -> None:
        """Tool result parts contain the actual handler return values."""

        async def handler(name: str, args: dict) -> str:
            return f"result_for_{name}"

        multi_tool_response = AIResponse(
            content="",
            tool_calls=[
                AIToolCall(id="tc1", name="alpha", arguments={}),
                AIToolCall(id="tc2", name="beta", arguments={}),
            ],
        )
        provider = MockAIProvider(ai_responses=[multi_tool_response, _final_response()])
        ch = AIChannel(
            "ai1",
            provider=provider,
            tool_handler=handler,
            max_tool_rounds=200,
            tool_loop_timeout_seconds=None,
        )

        context = AIContext(messages=[AIMessage(role="user", content="go")])
        await run_tool_loop(ch, context)

        tool_msg = context.messages[2]
        assert tool_msg.role == "tool"
        results = tool_msg.content
        # Results match handler output, keyed by tool name
        result_map = {r.name: r.result for r in results}
        assert result_map["alpha"] == "result_for_alpha"
        assert result_map["beta"] == "result_for_beta"


class TestEvictionToolAvailableMidLoop:
    """A mid-loop eviction must make ``read_stored_result`` callable
    in the same turn.

    The eviction preview tells the model to page the result back with
    ``read_stored_result``, but the definition was only injected at
    ``_build_context`` time — the next inbound event — while every round
    re-filters from the frozen turn snapshot. A one-shot automation run
    (webhook, schedule) has no next event at all, so its evicted content
    was unreachable exactly when the preview recommended reading it, and
    the model burned rounds hunting for a tool that did not exist.
    """

    async def test_read_stored_result_is_injected_the_round_after_eviction(
        self, streaming: bool
    ) -> None:
        large = "\n".join(f"NEEDLE-{i} " + "x" * 80 for i in range(200))
        provider = MockAIProvider(
            ai_responses=[
                _tool_response(tool_name="search"),
                AIResponse(
                    content="",
                    tool_calls=[
                        AIToolCall(
                            id="tc2",
                            name="read_stored_result",
                            arguments={"result_id": "evicted_tc1"},
                        )
                    ],
                ),
                _final_response(),
            ]
        )
        handler = AsyncMock(return_value=large)
        ch = AIChannel(
            "ai1",
            provider=provider,
            tool_handler=handler,
            evict_threshold_tokens=100,
        )

        context = AIContext(messages=[AIMessage(role="user", content="go")])
        await run_tool_loop(ch, context)

        # The round *after* the eviction advertises the re-read tool…
        assert len(provider.calls) == 3
        round2_tools = [t.name for t in (provider.calls[1].tools or [])]
        assert "read_stored_result" in round2_tools

        # …and the call is channel-managed: the user handler ran only for
        # the evicting tool, never for read_stored_result.
        assert handler.await_count == 1

        # The paged content actually came back into the conversation.
        final_messages = str(provider.calls[2].messages)
        assert "NEEDLE-0" in final_messages

    async def test_no_injection_when_nothing_was_evicted(self, streaming: bool) -> None:
        provider = MockAIProvider(
            ai_responses=[_tool_response(tool_name="search"), _final_response()]
        )
        handler = AsyncMock(return_value="small result")
        ch = AIChannel(
            "ai1",
            provider=provider,
            tool_handler=handler,
            evict_threshold_tokens=5000,
        )

        context = AIContext(messages=[AIMessage(role="user", content="go")])
        await run_tool_loop(ch, context)

        assert len(provider.calls) == 2
        round2_tools = [t.name for t in (provider.calls[1].tools or [])]
        assert "read_stored_result" not in round2_tools
