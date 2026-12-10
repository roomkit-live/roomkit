"""Tests for delivery worker execution and loop."""

from __future__ import annotations

import asyncio
import contextlib
from unittest.mock import AsyncMock, MagicMock, patch

from roomkit.core.hooks import SyncPipelineResult
from roomkit.delivery.base import DeliveryItem, DeliveryItemStatus
from roomkit.delivery.memory import InMemoryDeliveryBackend
from roomkit.delivery.worker import execute_delivery, fire_delivery_hooks, run_worker_loop
from roomkit.models.delivery import DeliveryOutcome
from roomkit.models.enums import HookTrigger


def _mock_kit() -> MagicMock:
    kit = MagicMock()
    kit.process_inbound = AsyncMock()
    kit.get_channel = MagicMock(return_value=None)
    kit.store.list_bindings = AsyncMock(return_value=[])
    kit._build_context = AsyncMock(return_value=MagicMock())
    kit.hook_engine = MagicMock()
    # AFTER_DELIVER's hooks are started, not awaited (RFC §9.3).
    kit.hook_engine._start_async_hooks = MagicMock()
    # BEFORE_DELIVER is SYNC (RFC §9.2): it returns a pipeline result the
    # worker reads to decide whether the item goes out at all.
    kit.hook_engine.run_sync_hooks = AsyncMock(return_value=SyncPipelineResult(allowed=True))
    return kit


class TestExecuteDelivery:
    async def test_calls_strategy_deliver(self) -> None:
        kit = _mock_kit()
        item = DeliveryItem(
            room_id="r1",
            content="hello",
            strategy={"type": "immediate", "params": {}},
        )

        with patch("roomkit.delivery.worker.deserialize_strategy") as mock_deser:
            mock_strategy = AsyncMock()
            mock_deser.return_value = mock_strategy
            await execute_delivery(kit, item)

            mock_strategy.deliver.assert_called_once()
            ctx = mock_strategy.deliver.call_args[0][0]
            assert ctx.room_id == "r1"
            assert ctx.content == "hello"

    async def test_passes_channel_id_and_metadata(self) -> None:
        kit = _mock_kit()
        item = DeliveryItem(
            room_id="r1",
            content="msg",
            channel_id="ch1",
            metadata={"key": "val"},
        )

        with patch("roomkit.delivery.worker.deserialize_strategy") as mock_deser:
            mock_strategy = AsyncMock()
            mock_deser.return_value = mock_strategy
            await execute_delivery(kit, item)

            ctx = mock_strategy.deliver.call_args[0][0]
            assert ctx.channel_id == "ch1"
            assert ctx.metadata == {"key": "val"}


class TestDeliveryHooks:
    async def test_before_deliver_fires_before_strategy(self) -> None:
        kit = _mock_kit()
        item = DeliveryItem(room_id="r1", content="hello")

        call_order: list[str] = []

        async def _sync_hook(*_a: object, **_kw: object) -> SyncPipelineResult:
            call_order.append("hook")
            return SyncPipelineResult(allowed=True)

        kit.hook_engine.run_sync_hooks = AsyncMock(side_effect=_sync_hook)
        kit.hook_engine._start_async_hooks = MagicMock(
            side_effect=lambda *a, **kw: call_order.append("hook")
        )

        with patch("roomkit.delivery.worker.deserialize_strategy") as mock_deser:
            mock_strategy = AsyncMock()

            async def track_deliver(ctx: object) -> None:
                call_order.append("deliver")

            mock_strategy.deliver = track_deliver
            mock_deser.return_value = mock_strategy
            await execute_delivery(kit, item)

        # hook (BEFORE) → deliver → hook (AFTER)
        assert call_order == ["hook", "deliver", "hook"]

    async def test_after_deliver_fires_even_on_failure(self) -> None:
        kit = _mock_kit()
        item = DeliveryItem(room_id="r1", content="hello")

        with patch("roomkit.delivery.worker.deserialize_strategy") as mock_deser:
            mock_strategy = AsyncMock()
            mock_strategy.deliver = AsyncMock(side_effect=RuntimeError("boom"))
            mock_deser.return_value = mock_strategy

            with contextlib.suppress(RuntimeError):
                await execute_delivery(kit, item)

        # One of each: BEFORE_DELIVER decides (sync), AFTER_DELIVER reports.
        assert kit.hook_engine.run_sync_hooks.call_count == 1
        assert kit.hook_engine._start_async_hooks.call_count == 1
        after_call = kit.hook_engine._start_async_hooks.call_args_list[0]
        trigger = after_call[0][1]
        assert trigger == HookTrigger.AFTER_DELIVER

    async def test_after_deliver_metadata_contains_error(self) -> None:
        kit = _mock_kit()
        item = DeliveryItem(room_id="r1", content="hello")

        with patch("roomkit.delivery.worker.deserialize_strategy") as mock_deser:
            mock_strategy = AsyncMock()
            mock_strategy.deliver = AsyncMock(side_effect=ValueError("bad"))
            mock_deser.return_value = mock_strategy

            with contextlib.suppress(ValueError):
                await execute_delivery(kit, item)

        after_event = kit.hook_engine._start_async_hooks.call_args_list[0][0][2]
        assert after_event.metadata.get("error") == "bad"

    async def test_hook_failure_does_not_abort_delivery(self) -> None:
        kit = _mock_kit()
        kit._build_context = AsyncMock(side_effect=RuntimeError("no room"))
        item = DeliveryItem(room_id="r1", content="hello")

        with patch("roomkit.delivery.worker.deserialize_strategy") as mock_deser:
            mock_strategy = AsyncMock()
            mock_deser.return_value = mock_strategy
            # Should not raise — hook failure is swallowed
            await execute_delivery(kit, item)
            mock_strategy.deliver.assert_called_once()

    async def test_fire_hooks_directly(self) -> None:
        kit = _mock_kit()
        # A delivery that reports nothing keeps the caller's own keys, the
        # report's among them (RFC §10.1.2 stamps them on a report alone).
        caller = {"silent": True, "report": "weekly"}
        item = DeliveryItem(room_id="r1", content="test", channel_id="ch1", metadata=caller)

        await fire_delivery_hooks(kit, item, HookTrigger.BEFORE_DELIVER)

        kit._build_context.assert_called_once_with("r1")
        kit.hook_engine.run_sync_hooks.assert_called_once()
        call_args = kit.hook_engine.run_sync_hooks.call_args[0]
        assert call_args[0] == "r1"
        assert call_args[1] == HookTrigger.BEFORE_DELIVER
        event = call_args[2]
        assert event.metadata["channel_id"] == "ch1"
        assert event.metadata["delivery_item_id"] == item.id
        assert event.metadata.items() >= caller.items()


class TestRunWorkerLoop:
    async def test_acks_on_success(self) -> None:
        kit = _mock_kit()
        backend = InMemoryDeliveryBackend()
        item = DeliveryItem(room_id="r1", content="hello")
        await backend.enqueue(item)

        sent = AsyncMock(return_value=DeliveryOutcome(status="sent"))
        with patch("roomkit.delivery.worker.execute_delivery", sent):
            task = asyncio.create_task(run_worker_loop(backend, kit, "w1", poll_timeout=0.1))
            async with asyncio.timeout(5):  # delivered, then acked
                while not sent.await_count or item.id in backend._in_flight:
                    await asyncio.sleep(0.005)
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        # Delivered once and acked: neither retried nor dead-lettered.
        sent.assert_awaited_once()
        assert await backend.get_queue_depth() == 0
        assert await backend.get_dead_letter_items() == []
        assert item.id not in backend._in_flight

    async def test_nacks_on_failure(self) -> None:
        kit = _mock_kit()
        backend = InMemoryDeliveryBackend(retry_delay=0)
        item = DeliveryItem(room_id="r1", content="hello", max_retries=2)
        await backend.enqueue(item)

        with patch("roomkit.delivery.worker.execute_delivery", side_effect=RuntimeError("boom")):
            task = asyncio.create_task(run_worker_loop(backend, kit, "w1", poll_timeout=0.1))
            async with asyncio.timeout(5):  # its retries exhausted
                while not await backend.get_dead_letter_items():
                    await asyncio.sleep(0.005)
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        # After max_retries=2, item should be dead-lettered
        dl = await backend.get_dead_letter_items()
        assert len(dl) == 1
        assert dl[0].status == DeliveryItemStatus.DEAD_LETTER

    async def test_loop_cancellation(self) -> None:
        kit = _mock_kit()
        backend = InMemoryDeliveryBackend()

        task = asyncio.create_task(run_worker_loop(backend, kit, "w1", poll_timeout=0.1))
        for _ in range(3):  # the loop waiting on its first poll
            await asyncio.sleep(0)
        task.cancel()

        with contextlib.suppress(asyncio.CancelledError):
            await task

        assert task.cancelled()


async def test_nack_write_is_retried_without_repeating_delivery() -> None:
    backend = AsyncMock()
    item = DeliveryItem(room_id="r1", content="hello")
    backend.dequeue.side_effect = [[item], asyncio.CancelledError()]
    backend.nack.side_effect = [ConnectionError("offline"), None]
    with (
        patch(
            "roomkit.delivery.worker.execute_delivery", side_effect=RuntimeError("failed")
        ) as run,
        patch("roomkit.delivery.worker.asyncio.sleep", new_callable=AsyncMock),
        contextlib.suppress(asyncio.CancelledError),
    ):
        await run_worker_loop(backend, _mock_kit(), "w1")
    assert run.await_count == 1
    assert backend.nack.await_count == 2
    assert backend.dequeue.await_count == 2
