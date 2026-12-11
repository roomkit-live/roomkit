"""AudioFocus: the other applications lowered while one holder holds it (RFC §12.13)."""

from __future__ import annotations

import asyncio

import pytest

from roomkit.voice import AudioFocus, AudioFocusConfig, DuckingProvider, MockDuckingProvider


class _HeldProvider(DuckingProvider):
    """Each call waits until the test lets it return."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def lower(self, level_db: float, fade_ms: int) -> None:
        self.calls.append("lower")
        self.entered.set()
        await self.release.wait()

    async def restore(self, fade_ms: int) -> None:
        self.calls.append("restore")


class TestConfig:
    def test_defaults(self) -> None:
        config = AudioFocusConfig()
        assert (config.level_db, config.fade_ms) == (-15.0, 300)

    @pytest.mark.parametrize(
        ("level_db", "fade_ms"),
        [(1.0, 300), (-61.0, 300), (float("nan"), 300), (float("-inf"), 300), (-15.0, -1)]
        + [(-15.0, 5001), (-15.0, 300.5), (True, 300), (-15.0, False)],
    )
    def test_a_config_out_of_its_bounds_is_refused(self, level_db, fade_ms) -> None:
        with pytest.raises(ValueError):
            AudioFocusConfig(level_db=level_db, fade_ms=fade_ms)

    @pytest.mark.parametrize(("level_db", "fade_ms"), [(-60, 0), (0, 5000), (-20.5, 1)])
    def test_its_bounds_are_accepted(self, level_db, fade_ms) -> None:
        AudioFocusConfig(level_db=level_db, fade_ms=fade_ms)


class TestHolders:
    async def test_the_first_request_lowers_with_the_config(self) -> None:
        provider = MockDuckingProvider()
        focus = AudioFocus(provider, AudioFocusConfig(level_db=-20.0, fade_ms=150))
        assert await focus.request("session") is True
        assert provider.calls == [("lower", -20.0, 150)]
        assert focus.holders == ["session"]
        assert focus.lowered
        assert focus.error is None

    async def test_a_second_holder_calls_nothing_and_the_last_abandon_restores(self) -> None:
        provider = MockDuckingProvider()
        focus = AudioFocus(provider)
        await focus.request("wake-word")
        assert await focus.request("session") is True
        await focus.abandon("wake-word")
        assert provider.calls == [("lower", -15.0, 300)]
        assert focus.holders == ["session"]

        await focus.abandon("session")
        assert provider.calls == [("lower", -15.0, 300), ("restore", 300)]
        assert not focus.lowered

    async def test_a_holder_requesting_again_holds_once(self) -> None:
        provider = MockDuckingProvider()
        focus = AudioFocus(provider)
        await focus.request("session")
        await focus.request("session")
        assert focus.holders == ["session"]
        await focus.abandon("session")
        assert provider.calls[-1] == ("restore", 300)

    async def test_an_abandon_by_no_holder_changes_nothing(self) -> None:
        provider = MockDuckingProvider()
        focus = AudioFocus(provider)
        await focus.abandon("nobody")
        await focus.request("session")
        await focus.abandon("nobody")
        assert provider.calls == [("lower", -15.0, 300)]
        assert focus.lowered


class TestFailures:
    async def test_a_failed_lowering_fails_no_request_and_is_not_tried_again(self) -> None:
        provider = MockDuckingProvider(fail_lower=True)
        focus = AudioFocus(provider)
        assert await focus.request("session") is False
        assert await focus.request("wake-word") is False
        assert focus.holders == ["session", "wake-word"]
        assert focus.error == "mock lowering refused"

        await focus.abandon("session")
        await focus.abandon("wake-word")
        assert provider.calls == [("lower", -15.0, 300)]

        provider.fail_lower = False
        assert await focus.request("session") is True
        assert focus.error is None

    async def test_a_failed_restoring_fails_no_abandon(self) -> None:
        provider = MockDuckingProvider(fail_restore=True)
        focus = AudioFocus(provider)
        await focus.request("session")
        await focus.abandon("session")
        assert not focus.lowered
        assert focus.error == "mock restoring refused"

        assert await focus.request("session") is True
        assert provider.calls[-1] == ("lower", -15.0, 300)


class TestOneCallAtATime:
    async def test_an_abandon_during_the_lowering_restores_once_it_returned(self) -> None:
        provider = _HeldProvider()
        focus = AudioFocus(provider)
        request = asyncio.create_task(focus.request("session"))
        await provider.entered.wait()
        abandon = asyncio.create_task(focus.abandon("session"))
        await asyncio.sleep(0)
        assert provider.calls == ["lower"]

        provider.release.set()
        assert await request is False
        await abandon
        assert provider.calls == ["lower", "restore"]
        assert not focus.lowered

    async def test_a_request_during_the_lowering_returns_once_it_is_done(self) -> None:
        provider = _HeldProvider()
        focus = AudioFocus(provider)
        first = asyncio.create_task(focus.request("wake-word"))
        await provider.entered.wait()
        second = asyncio.create_task(focus.request("session"))
        await asyncio.sleep(0)
        assert not second.done()

        provider.release.set()
        assert await first is True
        assert await second is True
        assert provider.calls == ["lower"]

    async def test_a_cancelled_request_leaves_no_hold(self) -> None:
        provider = _HeldProvider()
        focus = AudioFocus(provider)
        request = asyncio.create_task(focus.request("session"))
        await provider.entered.wait()
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        assert focus.holders == []

        provider.release.set()
        await focus.close()
        assert provider.calls == ["lower", "restore"]

    async def test_a_cancelled_request_leaves_the_other_holders_lowered(self) -> None:
        provider = _HeldProvider()
        focus = AudioFocus(provider)
        held = asyncio.create_task(focus.request("wake-word"))
        await provider.entered.wait()
        cancelled = asyncio.create_task(focus.request("session"))
        await asyncio.sleep(0)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled

        provider.release.set()
        assert await held is True
        assert focus.holders == ["wake-word"]
        assert provider.calls == ["lower"]


class TestClose:
    async def test_close_restores_then_closes_the_provider(self) -> None:
        provider = MockDuckingProvider()
        focus = AudioFocus(provider)
        await focus.request("a")
        await focus.request("b")
        await focus.close()
        assert focus.holders == []
        assert provider.calls == [("lower", -15.0, 300), ("restore", 300), ("close",)]

    async def test_after_close_nothing_is_held(self) -> None:
        provider = MockDuckingProvider()
        focus = AudioFocus(provider)
        await focus.close()
        assert await focus.request("session") is False
        await focus.abandon("session")
        await focus.close()
        assert focus.holders == []
        assert provider.calls == [("close",)]
