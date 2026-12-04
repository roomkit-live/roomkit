"""Tests for AIChannel retry, fallback, and graceful degradation."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, patch

import pytest

from roomkit.channels import FallbackRouter
from roomkit.channels.ai import AIChannel
from roomkit.core.retry import retry_with_backoff
from roomkit.models.channel import RetryPolicy
from roomkit.providers.ai.base import (
    AIContext,
    AIMessage,
    AIResponse,
    ProviderError,
    StreamDone,
    StreamEvent,
    StreamTextDelta,
    StreamThinkingDelta,
    StreamToolCall,
    StreamUsage,
)
from roomkit.providers.ai.mock import MockAIProvider
from tests.routed_generation import routed_generation


class _ApplicationError(Exception):
    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


async def _answer(ch: AIChannel, context: AIContext) -> str:
    """What one generation through the channel's retry and re-routing said."""
    events = [event async for event in routed_generation(ch, context)]
    return "".join(event.text for event in events if isinstance(event, StreamTextDelta))


class TestRetry:
    async def test_succeeds_first_try(self) -> None:
        """No retry when first attempt succeeds."""
        provider = MockAIProvider(responses=["ok"])
        ch = AIChannel("ai1", provider=provider, retry_policy=RetryPolicy(max_retries=3))

        context = AIContext(messages=[AIMessage(role="user", content="hi")])
        response = await _answer(ch, context)

        assert response == "ok"
        assert len(provider.calls) == 1

    @pytest.mark.parametrize("error_type", [ProviderError, _ApplicationError])
    async def test_retries_on_retryable_error(
        self, error_type: type[ProviderError] | type[_ApplicationError]
    ) -> None:
        """Retries up to max_retries on retryable errors then succeeds."""
        call_count = 0

        async def flaky_generate(context: AIContext) -> AIResponse:
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                raise error_type("rate limited", retryable=True)
            return AIResponse(content="recovered")

        provider = MockAIProvider()
        provider.generate = flaky_generate  # type: ignore[assignment]
        ch = AIChannel(
            "ai1",
            provider=provider,
            retry_policy=RetryPolicy(max_retries=3, base_delay_seconds=0.01),
        )

        context = AIContext(messages=[AIMessage(role="user", content="hi")])
        response = await _answer(ch, context)

        assert response == "recovered"
        assert call_count == 3  # 2 failures + 1 success

    @pytest.mark.parametrize("error_type", [ProviderError, _ApplicationError])
    async def test_non_retryable_error_raises_immediately(
        self, error_type: type[ProviderError] | type[_ApplicationError]
    ) -> None:
        """Non-retryable errors are raised without retry."""
        call_count = 0

        async def auth_fail(context: AIContext) -> AIResponse:
            nonlocal call_count
            call_count += 1
            raise error_type("permanent refusal", retryable=False)

        provider = MockAIProvider()
        provider.generate = auth_fail  # type: ignore[assignment]
        ch = AIChannel(
            "ai1",
            provider=provider,
            retry_policy=RetryPolicy(max_retries=3, base_delay_seconds=0.01),
        )

        context = AIContext(messages=[AIMessage(role="user", content="hi")])
        with pytest.raises(error_type, match="permanent refusal"):
            await _answer(ch, context)

        assert call_count == 1  # No retry

    async def test_all_retries_exhausted_raises(self) -> None:
        """Raises last error when all retries are exhausted (no fallback)."""

        async def always_fail(context: AIContext) -> AIResponse:
            raise ProviderError("overloaded", retryable=True, status_code=529)

        provider = MockAIProvider()
        provider.generate = always_fail  # type: ignore[assignment]
        ch = AIChannel(
            "ai1",
            provider=provider,
            retry_policy=RetryPolicy(max_retries=2, base_delay_seconds=0.01),
        )

        context = AIContext(messages=[AIMessage(role="user", content="hi")])
        with pytest.raises(ProviderError, match="overloaded"):
            await _answer(ch, context)

    async def test_backoff_delays_are_exponential(self) -> None:
        """Verify delays follow exponential backoff pattern."""
        delays: list[float] = []

        async def tracking_sleep(seconds: float) -> None:
            delays.append(seconds)
            # Don't actually sleep in tests

        async def always_fail(context: AIContext) -> AIResponse:
            raise ProviderError("overloaded", retryable=True, status_code=503)

        provider = MockAIProvider()
        provider.generate = always_fail  # type: ignore[assignment]
        ch = AIChannel(
            "ai1",
            provider=provider,
            retry_policy=RetryPolicy(
                max_retries=3,
                base_delay_seconds=1.0,
                max_delay_seconds=10.0,
                exponential_base=2.0,
            ),
        )

        context = AIContext(messages=[AIMessage(role="user", content="hi")])
        with (
            patch("roomkit.channels._ai_resilience.asyncio.sleep", tracking_sleep),
            pytest.raises(ProviderError),
        ):
            await _answer(ch, context)

        assert len(delays) == 3  # 3 retries
        assert delays[0] == pytest.approx(1.0)  # 1.0 * 2^0
        assert delays[1] == pytest.approx(2.0)  # 1.0 * 2^1
        assert delays[2] == pytest.approx(4.0)  # 1.0 * 2^2

    async def test_no_retry_when_policy_is_none(self) -> None:
        """Without retry policy, errors are raised immediately."""

        async def fail(context: AIContext) -> AIResponse:
            raise ProviderError("error", retryable=True, status_code=503)

        provider = MockAIProvider()
        provider.generate = fail  # type: ignore[assignment]
        ch = AIChannel("ai1", provider=provider)  # No retry_policy

        context = AIContext(messages=[AIMessage(role="user", content="hi")])
        with pytest.raises(ProviderError):
            await _answer(ch, context)


class TestFallbackRouter:
    async def test_fallback_triggers_after_retry_exhaustion(self) -> None:
        """Fallback provider is used when primary exhausts all retries."""

        async def primary_fail(context: AIContext) -> AIResponse:
            raise ProviderError("overloaded", retryable=True, status_code=529)

        provider = MockAIProvider()
        provider.generate = primary_fail  # type: ignore[assignment]
        fallback = MockAIProvider(responses=["fallback response"])

        ch = AIChannel(
            "ai1",
            router=FallbackRouter(provider, fallback),
            retry_policy=RetryPolicy(max_retries=1, base_delay_seconds=0.01),
        )

        context = AIContext(messages=[AIMessage(role="user", content="hi")])
        response = await _answer(ch, context)

        assert response == "fallback response"
        assert len(fallback.calls) == 1

    @pytest.mark.parametrize("error_type", [ProviderError, _ApplicationError])
    @pytest.mark.parametrize("fallback_type", [ProviderError, ValueError, asyncio.CancelledError])
    @pytest.mark.parametrize("emits", [False, True], ids=["silent", "spoke"])
    async def test_fallback_failure_raises_original_error(
        self,
        error_type: type[ProviderError] | type[_ApplicationError],
        fallback_type: type[BaseException],
        emits: bool,
    ) -> None:
        """Only a fallback that handed nothing leaves the original error;
        cancellation always propagates unchanged."""

        primary_error = error_type("primary error", retryable=True)
        fallback_error = fallback_type("fallback error")

        async def primary_fail(context: AIContext) -> AIResponse:
            raise primary_error

        async def fallback_fail(context: AIContext) -> AsyncIterator[StreamEvent]:
            if emits:
                yield StreamTextDelta(text="partial answer")
            raise fallback_error

        provider = MockAIProvider()
        provider.generate = primary_fail  # type: ignore[assignment]
        fallback = MockAIProvider()
        fallback.generate_structured_stream = fallback_fail  # type: ignore[assignment]

        router = FallbackRouter(provider, fallback)
        router.route = AsyncMock(wraps=router.route)  # type: ignore[method-assign]
        ch = AIChannel(
            "ai1",
            router=router,
            retry_policy=RetryPolicy(max_retries=1, base_delay_seconds=0.01),
        )

        context = AIContext(messages=[AIMessage(role="user", content="hi")])
        expected = (
            fallback_error
            if emits or isinstance(fallback_error, asyncio.CancelledError)
            else primary_error
        )
        with pytest.raises(type(expected)) as exc_info:
            await _answer(ch, context)

        assert exc_info.value is expected
        if expected is primary_error:
            assert exc_info.value.__cause__ is fallback_error
        assert router.route.call_args.args[0].failed is primary_error

    async def test_no_fallback_on_first_try_success(self) -> None:
        """Fallback is not called when primary succeeds."""
        provider = MockAIProvider(responses=["primary ok"])
        fallback = MockAIProvider(responses=["fallback"])

        ch = AIChannel(
            "ai1",
            router=FallbackRouter(provider, fallback),
            retry_policy=RetryPolicy(max_retries=3),
        )

        context = AIContext(messages=[AIMessage(role="user", content="hi")])
        response = await _answer(ch, context)

        assert response == "primary ok"
        assert len(fallback.calls) == 0

    async def test_no_fallback_on_non_retryable_error(self) -> None:
        """Fallback is not used for non-retryable errors (they raise immediately)."""

        async def auth_fail(context: AIContext) -> AIResponse:
            raise ProviderError("bad key", retryable=False, status_code=401)

        provider = MockAIProvider()
        provider.generate = auth_fail  # type: ignore[assignment]
        fallback = MockAIProvider(responses=["fallback"])

        ch = AIChannel(
            "ai1",
            router=FallbackRouter(provider, fallback),
            retry_policy=RetryPolicy(max_retries=3, base_delay_seconds=0.01),
        )

        context = AIContext(messages=[AIMessage(role="user", content="hi")])
        with pytest.raises(ProviderError, match="bad key"):
            await _answer(ch, context)

        assert len(fallback.calls) == 0


class TestStreamRetry:
    async def test_stream_succeeds_first_try(self) -> None:
        """Streaming completes without retry on success."""
        provider = MockAIProvider(responses=["stream ok"], streaming=True)
        ch = AIChannel(
            "ai1",
            provider=provider,
            retry_policy=RetryPolicy(max_retries=3),
        )

        context = AIContext(messages=[AIMessage(role="user", content="hi")])
        events = []
        async for event in ch._generate_stream_with_retry(context):
            events.append(event)

        text_events = [e for e in events if isinstance(e, StreamTextDelta)]
        assert len(text_events) == 1
        assert text_events[0].text == "stream ok"

    async def test_stream_retries_on_retryable_error(self) -> None:
        """Stream retries on retryable error then succeeds."""
        call_count = 0

        async def flaky_stream(context: AIContext):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ProviderError("rate limited", retryable=True, status_code=429)
            yield StreamTextDelta(text="recovered")
            yield StreamDone(finish_reason="stop")

        provider = MockAIProvider(streaming=True)
        provider.generate_structured_stream = flaky_stream  # type: ignore[assignment]
        ch = AIChannel(
            "ai1",
            provider=provider,
            retry_policy=RetryPolicy(max_retries=3, base_delay_seconds=0.01),
        )

        context = AIContext(messages=[AIMessage(role="user", content="hi")])
        events = []
        async for event in ch._generate_stream_with_retry(context):
            events.append(event)

        text_events = [e for e in events if isinstance(e, StreamTextDelta)]
        assert len(text_events) == 1
        assert text_events[0].text == "recovered"

    async def test_stream_fallback_on_exhaustion(self) -> None:
        """Stream falls back to fallback provider after exhausting retries."""

        async def always_fail_stream(context: AIContext):
            raise ProviderError("overloaded", retryable=True, status_code=529)
            yield  # pragma: no cover — make it an async generator

        provider = MockAIProvider(streaming=True)
        provider.generate_structured_stream = always_fail_stream  # type: ignore[assignment]
        fallback = MockAIProvider(responses=["fallback stream"], streaming=True)

        ch = AIChannel(
            "ai1",
            router=FallbackRouter(provider, fallback),
            retry_policy=RetryPolicy(max_retries=1, base_delay_seconds=0.01),
        )

        context = AIContext(messages=[AIMessage(role="user", content="hi")])
        events = []
        async for event in routed_generation(ch, context):
            events.append(event)

        text_events = [e for e in events if isinstance(e, StreamTextDelta)]
        assert len(text_events) == 1
        assert text_events[0].text == "fallback stream"

    @pytest.mark.parametrize("error_type", [ProviderError, _ApplicationError])
    @pytest.mark.parametrize(
        ("first", "tries"),
        [
            pytest.param([StreamThinkingDelta(thinking="Let me think.")], 2, id="reasoned"),
            pytest.param(
                [StreamThinkingDelta(thinking="Let me think."), StreamTextDelta(text="Partial")],
                1,
                id="spoke",
            ),
            pytest.param([StreamUsage(usage={"input_tokens": 40})], 2, id="told-its-input"),
            pytest.param([StreamToolCall(id="call1", name="tool", arguments={})], 1, id="called"),
            pytest.param([StreamDone(finish_reason="stop")], 1, id="done"),
        ],
    )
    async def test_a_stream_that_handed_no_answer_is_tried_again(
        self,
        first: list[StreamEvent],
        tries: int,
        error_type: type[ProviderError] | type[_ApplicationError],
    ) -> None:
        """Reasoning alone is no part of the answer handed (RFC §6.4,
        RMK-1542), nor is the input a provider tells as its stream starts
        (RMK-369): a stream cut after them is tried again; one that also
        wrote text is not."""
        calls = 0

        async def cut_after_first(context: AIContext):
            nonlocal calls
            calls += 1
            if calls == 1:
                for event in first:
                    yield event
                raise error_type("connection reset", retryable=True)
            yield StreamTextDelta(text="Asked again.")
            yield StreamDone(finish_reason="stop")

        provider = MockAIProvider(streaming=True)
        provider.generate_structured_stream = cut_after_first  # type: ignore[assignment]
        ch = AIChannel(
            "ai1",
            provider=provider,
            retry_policy=RetryPolicy(max_retries=2, base_delay_seconds=0.001),
        )
        context = AIContext(messages=[AIMessage(role="user", content="hi")])

        if tries == 1:
            with pytest.raises(error_type):
                await _answer(ch, context)
        else:
            assert await _answer(ch, context) == "Asked again."
        assert calls == tries


@pytest.mark.parametrize(
    ("error", "names", "tries"),
    [
        pytest.param(
            _ApplicationError("context window exceeded", retryable=True), [], 4, id="declared-yes"
        ),
        pytest.param(
            _ApplicationError("permanent", retryable=False), ["Exception"], 1, id="declared-no"
        ),
        pytest.param(ValueError("unmarked"), None, 4, id="no-list"),
        pytest.param(ValueError("named"), ["ValueError"], 4, id="named"),
        pytest.param(ConnectionError("derived"), ["OSError"], 4, id="base-class"),
        pytest.param(ValueError("excluded"), ["TimeoutError"], 1, id="excluded"),
        pytest.param(ValueError("excluded"), [], 1, id="empty-list"),
        pytest.param(asyncio.CancelledError(), None, 1, id="cancelled"),
    ],
)
async def test_delivery_and_ai_apply_the_same_retry_policy(
    error: BaseException, names: list[str] | None, tries: int
) -> None:
    policy = RetryPolicy(
        max_retries=3,
        base_delay_seconds=0.001,
        max_delay_seconds=0.001,
        retryable_errors=names,
    )
    calls = 0

    async def fails(context: AIContext) -> AIResponse:
        nonlocal calls
        calls += 1
        raise error

    provider = MockAIProvider()
    provider.generate = fails  # type: ignore[assignment]
    channel = AIChannel("ai1", provider=provider, retry_policy=policy)
    context = AIContext(messages=[AIMessage(role="user", content="hi")])
    with pytest.raises(type(error)) as delivery:
        await retry_with_backoff(fails, policy, context)
    assert delivery.value is error
    assert calls == tries
    calls = 0
    with pytest.raises(type(error)) as generation:
        await _answer(channel, context)
    assert generation.value is error
    assert calls == tries
