"""The runner's virtual clock (README, Setup ``virtual_clock`` and ``clock.advance``)."""

from __future__ import annotations

import asyncio
import time

import pytest

from tests.conformance._clock import VirtualClock


async def test_advances_that_add_up_to_a_wait_s_delay_end_it_whatever_the_start() -> None:
    # A start at which 999 ms then 1 ms, added as float seconds, fell one ulp
    # short of a 1 s wait's due time (the review of lot G3-B4).
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(time, "monotonic", lambda: 32767.87118867649)
        patch.setattr(time, "monotonic_ns", lambda: 32_767_871_188_676)
        clock = VirtualClock()
    waited = asyncio.ensure_future(clock.sleep(1.0))
    await asyncio.sleep(0)
    await clock.advance(999)
    assert not waited.done()
    await clock.advance(1)
    assert waited.done()


async def test_a_wait_for_the_rest_of_a_duration_ends_within_one_advance() -> None:
    # What is left of a duration, read off float readings, can be a few ulps,
    # under half a nanosecond (a turn's silence wait sleeps it): each such
    # wait still moves the clock on, so the advance ends (the light review of
    # lot G3-B4).
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(time, "monotonic_ns", lambda: 3_000_687_507_987)
        clock = VirtualClock()
    since = clock.monotonic()

    async def wait_out() -> None:
        while (overdue := clock.monotonic() - (since + 0.8)) < 0:
            await clock.sleep(-overdue)

    waited = asyncio.ensure_future(wait_out())
    await asyncio.sleep(0)
    await asyncio.wait_for(clock.advance(1000), 1.0)
    assert waited.done()
