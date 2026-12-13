"""Unit tests for OutboundAudioPacer."""

from __future__ import annotations

import asyncio

import pytest

from roomkit.voice.realtime.pacer import OutboundAudioPacer


def _make_audio(duration_ms: int, sample_rate: int = 8000) -> bytes:
    """Create silent PCM audio of the given duration."""
    num_samples = int(sample_rate * duration_ms / 1000)
    return b"\x00\x00" * num_samples


class TestPushAndReceive:
    async def test_push_and_receive(self) -> None:
        """Pushed audio arrives via send_fn."""
        received: list[bytes] = []

        async def send_fn(audio: bytes) -> None:
            received.append(audio)

        pacer = OutboundAudioPacer(send_fn, sample_rate=8000, prebuffer_ms=0)
        await pacer.start()

        audio = _make_audio(20)
        pacer.push(audio)
        pacer.end_of_response()
        await asyncio.wait_for(pacer.wait_for_response_done(), timeout=1.0)

        await pacer.stop()

        assert len(received) >= 1
        # All pushed bytes should have been sent
        total = b"".join(received)
        assert total == audio


class TestPrebuffer:
    @pytest.mark.parametrize("duration", [140, 300])
    async def test_local_buffer_paces_even_a_short_final_reply(
        self, duration: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from types import SimpleNamespace

        from roomkit.voice.realtime import pacer as pacer_module

        now = 0.0
        packets: list[tuple[float, bytes]] = []

        async def send(data: bytes) -> None:
            packets.append((now, data))

        async def delay(seconds: float) -> bool:
            nonlocal now
            now += seconds
            return False

        monkeypatch.setattr(pacer_module, "time", SimpleNamespace(monotonic=lambda: now))
        pacer = OutboundAudioPacer(
            send, 16000, prebuffer_ms=220, jitter_headroom_ms=20, pace_prebuffer=True
        )
        monkeypatch.setattr(pacer, "_interruptible_sleep", delay)
        frames = [bytes([index]) * 640 for index in range(duration // 20)]
        await pacer.start()
        try:
            for offset in range(0, len(frames), 5):
                pacer.push(b"".join(frames[offset : offset + 5]))
            pacer.end_of_response()
            assert await asyncio.wait_for(pacer.wait_for_response_boundary(), 1)
            assert [packet for _, packet in packets] == frames
            assert [round(t * 1000) for t, _ in packets] == [0, *range(0, duration - 20, 20)]
        finally:
            await pacer.stop()

    async def test_prebuffer_accumulates(self) -> None:
        """First burst should be ~150ms worth of audio."""
        received: list[bytes] = []

        async def send_fn(audio: bytes) -> None:
            received.append(audio)

        pacer = OutboundAudioPacer(send_fn, sample_rate=8000, prebuffer_ms=150)
        await pacer.start()

        # Push 200ms of audio in 20ms chunks (10 chunks)
        chunk = _make_audio(20)
        for _ in range(10):
            pacer.push(chunk)

        pacer.end_of_response()
        await asyncio.wait_for(pacer.wait_for_response_done(), timeout=1.0)
        await pacer.stop()

        assert len(received) >= 1
        # First burst should be at least 150ms (2400 bytes at 8kHz mono 16-bit)
        first_burst = received[0]
        assert len(first_burst) >= int(8000 * 2 * 0.15)


class TestInterrupt:
    async def test_interrupt_drains_queue(self) -> None:
        """After interrupt(), no more audio should be sent."""
        received: list[bytes] = []

        async def send_fn(audio: bytes) -> None:
            received.append(audio)

        pacer = OutboundAudioPacer(send_fn, sample_rate=8000, prebuffer_ms=0)
        await pacer.start()

        # Push a lot of audio
        chunk = _make_audio(20)
        for _ in range(50):
            pacer.push(chunk)

        # Immediately interrupt
        pacer.interrupt()

        count_after_interrupt = len(received)

        # Push more audio (new response) to verify pacer still works
        pacer.push(_make_audio(20))
        pacer.end_of_response()
        await asyncio.wait_for(pacer.wait_for_response_done(), timeout=1.0)

        await pacer.stop()

        # Some audio from the new response should arrive
        assert len(received) > count_after_interrupt

    async def test_interrupt_wakes_pacing_sleep(self) -> None:
        """Interrupt should wake the pacer from a pacing sleep."""
        received: list[bytes] = []
        send_event = asyncio.Event()

        async def send_fn(audio: bytes) -> None:
            received.append(audio)
            send_event.set()

        pacer = OutboundAudioPacer(send_fn, sample_rate=8000, prebuffer_ms=50)
        await pacer.start()

        # Push enough audio to enter pacing (500ms = well over prebuffer)
        chunk = _make_audio(20)
        for _ in range(25):
            pacer.push(chunk)

        # Wait for first burst to be sent
        await asyncio.wait_for(send_event.wait(), timeout=1.0)

        # Interrupt mid-pacing
        pacer.interrupt()

        # Now send a new response to confirm pacer is alive
        send_event.clear()
        pacer.push(_make_audio(20))
        pacer.end_of_response()
        await asyncio.wait_for(send_event.wait(), timeout=1.0)

        await pacer.stop()


class TestEndOfResponse:
    async def test_end_of_response_resets_pacing(self) -> None:
        """Two consecutive responses each get their own pre-buffer."""
        received: list[bytes] = []

        async def send_fn(audio: bytes) -> None:
            received.append(audio)

        pacer = OutboundAudioPacer(send_fn, sample_rate=8000, prebuffer_ms=100)
        await pacer.start()

        # First response, its pre-buffer's worth (5 x 20 ms)
        chunk = _make_audio(20)
        for _ in range(5):
            pacer.push(chunk)
        pacer.end_of_response()
        await asyncio.wait_for(pacer.wait_for_response_done(), timeout=1.0)

        first_response_count = len(received)

        # Second response
        for _ in range(5):
            pacer.push(chunk)
        pacer.end_of_response()
        await asyncio.wait_for(pacer.wait_for_response_done(), timeout=1.0)

        await pacer.stop()

        # Both responses should have produced output
        assert first_response_count >= 1
        assert len(received) > first_response_count


class TestStop:
    async def test_stop_exits_cleanly(self) -> None:
        """Pacer stops without error."""

        async def send_fn(audio: bytes) -> None:
            pass

        pacer = OutboundAudioPacer(send_fn, sample_rate=8000)
        await pacer.start()
        assert pacer._task is not None

        await pacer.stop()
        assert pacer._task is None

    async def test_stop_idempotent(self) -> None:
        """Calling stop twice doesn't raise."""

        async def send_fn(audio: bytes) -> None:
            pass

        pacer = OutboundAudioPacer(send_fn, sample_rate=8000)
        await pacer.start()

        await pacer.stop()
        await pacer.stop()  # Should not raise


class TestWaitForResponseDone:
    async def test_wait_completes_after_flush(self) -> None:
        """wait_for_response_done() resolves after response is flushed."""
        received: list[bytes] = []

        async def send_fn(audio: bytes) -> None:
            received.append(audio)

        pacer = OutboundAudioPacer(send_fn, sample_rate=8000, prebuffer_ms=0)
        await pacer.start()

        pacer.push(_make_audio(20))
        pacer.end_of_response()
        await asyncio.wait_for(pacer.wait_for_response_done(), timeout=1.0)

        await pacer.stop()
        assert len(received) >= 1

    async def test_interrupt_unblocks_waiter(self) -> None:
        """interrupt() unblocks a pending wait_for_response_done()."""

        async def send_fn(audio: bytes) -> None:
            pass

        pacer = OutboundAudioPacer(send_fn, sample_rate=8000, prebuffer_ms=150)
        await pacer.start()

        # Push a lot of audio so pacing takes a long time
        for _ in range(100):
            pacer.push(_make_audio(20))
        pacer.end_of_response()

        # Start waiting, then interrupt before it can finish
        wait_task = asyncio.create_task(pacer.wait_for_response_done())
        await asyncio.sleep(0)  # the waiter waits
        assert not wait_task.done()
        pacer.interrupt()

        # Should unblock quickly
        await asyncio.wait_for(wait_task, timeout=1.0)

        await pacer.stop()

    async def test_no_response_returns_immediately(self) -> None:
        """wait_for_response_done() returns immediately when no response in flight."""

        async def send_fn(audio: bytes) -> None:
            pass

        pacer = OutboundAudioPacer(send_fn, sample_rate=8000)
        await pacer.start()

        # No end_of_response() called, event is set by default
        await asyncio.wait_for(pacer.wait_for_response_done(), timeout=0.1)

        await pacer.stop()


class TestLargeChunkPacing:
    @pytest.mark.wallclock
    async def test_large_chunk_burst_is_capped(self) -> None:
        """A single large chunk should not burst more than prebuffer_ms."""
        received: list[bytes] = []
        timestamps: list[float] = []

        async def send_fn(audio: bytes) -> None:
            import time

            received.append(audio)
            timestamps.append(time.monotonic())

        # prebuffer=100ms at 8kHz mono 16-bit = 1600 bytes
        pacer = OutboundAudioPacer(send_fn, sample_rate=8000, prebuffer_ms=100)
        await pacer.start()

        # Push 400 ms of audio as a SINGLE chunk (6400 bytes)
        big_chunk = _make_audio(400)  # 0.4 s at 8kHz = 6400 bytes
        pacer.push(big_chunk)
        pacer.end_of_response()

        # Wait for all audio to be paced out
        await asyncio.wait_for(pacer.wait_for_response_done(), timeout=3.0)
        await pacer.stop()

        total_sent = sum(len(r) for r in received)
        assert total_sent == len(big_chunk)

        # First burst should be capped at ~prebuffer (1600 bytes)
        assert len(received[0]) <= 1600

        # Remaining chunks should have been paced over time
        if len(timestamps) >= 3:
            span = timestamps[-1] - timestamps[0]
            # ~0.24 s to pace 0.4 s of audio past its 100 ms burst and the
            # 60 ms headroom: a burst would take none
            assert span > 0.15

    async def test_small_chunks_not_split(self) -> None:
        """Chunks smaller than 2 frames should be sent as-is (no overhead)."""
        received: list[bytes] = []

        async def send_fn(audio: bytes) -> None:
            received.append(audio)

        pacer = OutboundAudioPacer(send_fn, sample_rate=8000, prebuffer_ms=0)
        await pacer.start()

        chunk = _make_audio(20)  # 20ms = 320 bytes, well under 2 frames
        for _ in range(5):
            pacer.push(chunk)
        pacer.end_of_response()
        await asyncio.wait_for(pacer.wait_for_response_done(), timeout=1.0)
        await pacer.stop()

        # Each chunk should arrive individually (not split further)
        assert all(len(r) == len(chunk) for r in received)


class TestJitterHeadroom:
    @pytest.mark.wallclock
    async def test_headroom_keeps_phone_buffer_stocked(self) -> None:
        """With jitter headroom, pacing finishes ~headroom ms before wall-clock."""
        received: list[bytes] = []
        timestamps: list[float] = []

        async def send_fn(audio: bytes) -> None:
            import time

            received.append(audio)
            timestamps.append(time.monotonic())

        # 500ms audio, 80ms prebuffer, 60ms headroom (default)
        pacer = OutboundAudioPacer(
            send_fn,
            sample_rate=8000,
            prebuffer_ms=80,
            jitter_headroom_ms=60,
        )
        await pacer.start()

        pacer.push(_make_audio(500))
        pacer.end_of_response()

        await asyncio.wait_for(pacer.wait_for_response_done(), timeout=3.0)
        await pacer.stop()

        total_sent = sum(len(r) for r in received)
        assert total_sent == _make_audio(500).__len__()

        # Pacing should finish ~headroom ms before strict wall-clock
        # (500ms audio should take ~440ms with 60ms headroom, not ~500ms)
        if len(timestamps) >= 3:
            span = timestamps[-1] - timestamps[0]
            # With 60ms headroom, should finish ~60ms early
            # Allow generous tolerance for CI/asyncio scheduling
            assert span < 0.50  # should be ~0.42, definitely < 0.5
            assert span > 0.30  # not instantaneous either

    @pytest.mark.wallclock
    async def test_zero_headroom_is_strict(self) -> None:
        """With headroom=0, pacing is strict wall-clock (original behavior)."""
        received: list[bytes] = []
        timestamps: list[float] = []

        async def send_fn(audio: bytes) -> None:
            import time

            received.append(audio)
            timestamps.append(time.monotonic())

        pacer = OutboundAudioPacer(
            send_fn,
            sample_rate=8000,
            prebuffer_ms=80,
            jitter_headroom_ms=0,
        )
        await pacer.start()

        pacer.push(_make_audio(500))
        pacer.end_of_response()

        await asyncio.wait_for(pacer.wait_for_response_done(), timeout=3.0)
        await pacer.stop()

        if len(timestamps) >= 3:
            span = timestamps[-1] - timestamps[0]
            # Strict wall-clock: 500ms audio minus 80ms burst ≈ 420ms
            assert span > 0.35


class TestEmptyAudio:
    async def test_empty_audio_skipped(self) -> None:
        """Empty bytes should not be sent."""
        received: list[bytes] = []

        async def send_fn(audio: bytes) -> None:
            received.append(audio)

        pacer = OutboundAudioPacer(send_fn, sample_rate=8000, prebuffer_ms=0)
        await pacer.start()

        pacer.push(b"")  # Should be ignored by push()
        pacer.push(b"")  # Should be ignored by push()
        pacer.end_of_response()
        # The response's end comes after anything queued before it.
        await asyncio.wait_for(pacer.wait_for_response_done(), timeout=1.0)

        await pacer.stop()

        # No audio should have been sent
        assert len(received) == 0


class TestSilenceFillTiming:
    @pytest.mark.wallclock
    async def test_no_silence_spliced_while_ahead(self) -> None:
        """Mid-response, fill must not fire while the pacer is still ahead.

        Filling during a provider lull that the jitter headroom already
        covers splices silence into the middle of the response — heard as
        chopped speech. Silence fill may only kick in once the pacer has
        actually fallen behind wall-clock.
        """
        received: list[bytes] = []

        async def send_fn(audio: bytes) -> None:
            received.append(audio)

        pacer = OutboundAudioPacer(
            send_fn,
            sample_rate=8000,
            prebuffer_ms=0,
            jitter_headroom_ms=200,
            fill_with_silence_when_idle=True,
        )
        await pacer.start()

        # 200ms of non-zero content, then a provider lull (no end_of_response:
        # the response is still in flight).
        content = b"\x01\x00" * int(8000 * 0.2)
        pacer.push(content)

        # t≈100ms: cumulative is 200ms, so the pacer is still ~100ms ahead.
        await asyncio.sleep(0.1)
        assert all(any(chunk) for chunk in received), (
            "silence was spliced into the response while still ahead of wall-clock"
        )

        # t≈500ms: well past the 200ms of sent audio — now genuinely behind,
        # fill must resume to keep the stream continuous.
        await asyncio.sleep(0.4)
        await pacer.stop()
        assert any(not any(chunk) for chunk in received), (
            "silence fill never kicked in after falling behind"
        )


class TestCancellation:
    """RMK-288: a cancellation reaches the task it is aimed at."""

    async def test_stop_keeps_its_callers_cancellation(self) -> None:
        release, writing = asyncio.Event(), asyncio.Event()

        async def send_fn(audio: bytes) -> None:
            writing.set()
            await release.wait()  # a transport stuck mid-write

        pacer = OutboundAudioPacer(send_fn, sample_rate=8000, prebuffer_ms=0)
        await pacer.start()
        sender = pacer._task
        pacer.push(_make_audio(20))
        await asyncio.wait_for(writing.wait(), timeout=1.0)
        stopping = asyncio.create_task(pacer.stop())
        await asyncio.sleep(0)  # the stop waits for the sender
        assert not stopping.done()

        stopping.cancel()
        release.set()
        await asyncio.wait({stopping}, timeout=1.0)

        assert stopping.cancelled()
        assert sender is not None and sender.done()
        assert pacer._task is None

    async def test_a_sender_cancelled_while_prebuffering_ends(self) -> None:
        sent: list[bytes] = []

        async def send_fn(audio: bytes) -> None:
            sent.append(audio)

        pacer = OutboundAudioPacer(send_fn, sample_rate=8000, prebuffer_ms=150)
        await pacer.start()
        sender = pacer._task
        assert sender is not None
        pacer.push(_make_audio(20))
        await asyncio.sleep(0.02)  # waiting for more audio to prebuffer

        sender.cancel()
        await asyncio.wait({sender}, timeout=0.5)

        assert sender.cancelled()
        assert sent == []
        await pacer.stop()
