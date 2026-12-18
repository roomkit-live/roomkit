"""AIChannel mixin for mid-run steering (cancel, inject, update prompt)."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from roomkit.channels._mark_copies import without_mark_copies
from roomkit.channels._realtime_context import held_by_causes
from roomkit.core.task_utils import CLOSE_WAIT_S, acting_tasks
from roomkit.models.steering import Cancel, InjectMessage, SteeringDirective, UpdateSystemPrompt
from roomkit.providers.ai.base import AIContext, AIMessage
from roomkit.tools.context import _current_loop_ctx, _ToolLoopContext

if TYPE_CHECKING:
    from roomkit.channels._ai_contract import _AIChannelContract
else:
    _AIChannelContract = object

logger = logging.getLogger("roomkit.channels.ai")


class AISteeringMixin(_AIChannelContract):
    """Handles steering directives that modify a running tool loop."""

    channel_id: str
    _active_loops: dict[str, _ToolLoopContext]

    def _get_loop_ctx(self) -> _ToolLoopContext:
        """Get the current tool loop context (from contextvar or create default)."""
        ctx = _current_loop_ctx.get()
        if ctx is None:
            # Fallback for code paths outside a tool loop
            ctx = _ToolLoopContext()
        return ctx

    def steer(
        self,
        directive: SteeringDirective,
        *,
        loop_id: str | None = None,
        room_id: str | None = None,
        turn_id: str | None = None,
    ) -> int:
        """Enqueue a steering directive for the tool loops it addresses (RFC §21.3).

        Safe to call from any coroutine. Cancel directives also set the
        fast-path cancel event so the loop can exit without waiting for
        the next drain point, and cut a generation that waits on its
        provider's next event. One channel object serves every room it is
        bound to, so a host names the one loop, room or turn it acts for.

        Args:
            directive: The steering directive to enqueue.
            loop_id: The loop to target.
            room_id: The room whose loops to target: a ``Cancel`` reaches
                every loop of the room, any other directive the room's most
                recent one, and never a loop of another room.
            turn_id: The turn whose loops to target, as the turn backend
                names it (RFC §10.6.8): a ``Cancel`` reaches every one, any
                other directive the most recent.

        Returns:
            How many loops the directive reached. A loop is reachable once
            its turn has started (its response stream is read), so a
            directive that comes before reaches none.

        Raises:
            ValueError: not exactly one of *loop_id*, *room_id* and
                *turn_id* given.
        """
        if sum(x is not None for x in (loop_id, room_id, turn_id)) != 1:
            raise ValueError("steer() addresses exactly one of a loop_id, a room_id or a turn_id")
        targets = self._steering_targets(directive, loop_id, room_id, turn_id)
        if not targets:
            logger.info("steer(): no active tool loop for %s", loop_id or room_id or turn_id)
            return 0
        for ctx in targets:
            ctx.steering_queue.put_nowait(directive)
            ctx.steering_pending.set()
            if isinstance(directive, Cancel):
                ctx.cancel_event.set()
                ctx.generation.cut()
                ctx.stop_waits()
        return len(targets)

    async def _end_running_turns(self) -> None:
        """Cut every turn still running, as the channel closes (RFC §9.3):
        the calls it runs are cancelled and reported cancelled, no further
        round is asked, and the close waits for the turns to end, at most
        :data:`CLOSE_WAIT_S`. A close from inside a turn (one of its calls,
        one of its hooks, a task they started) spares the current task and the
        realtime call whose handler is closing (a reasoning backend's agent,
        RFC §12.4), and does not wait for that turn; a turn an earlier close
        cut is not cut or waited for again."""
        spared = {*acting_tasks(), *held_by_causes()}
        ending = [
            ctx.ended
            for ctx in list(self._active_loops.values())
            if not ctx.closing and self._cut_turn(ctx, spared)
        ]
        if not ending:
            return
        waits = asyncio.gather(*(ended.wait() for ended in ending))
        try:
            await asyncio.wait_for(waits, CLOSE_WAIT_S)
        except TimeoutError:
            logger.warning(
                "Channel %s closed with %d turn(s) still running",
                self.channel_id,
                sum(not ended.is_set() for ended in ending),
            )

    @staticmethod
    def _cut_turn(ctx: _ToolLoopContext, spared: set[asyncio.Task[Any]]) -> bool:
        """Cut one turn: no further round, its calls cancelled but the *spared*
        tasks. Whether the close waits for it: not when it holds one of them,
        or runs the close."""
        ctx.closing = True
        ctx.cancel_event.set()
        holds_spared = False
        for task in list(ctx.cancellable):
            if task in spared:
                holds_spared = True
            else:
                task.cancel()
        return not holds_spared and _current_loop_ctx.get() is not ctx

    def _steering_targets(
        self,
        directive: SteeringDirective,
        loop_id: str | None,
        room_id: str | None,
        turn_id: str | None = None,
    ) -> list[_ToolLoopContext]:
        """The running loops *directive* reaches at the one address
        :meth:`steer` was given: none that has read its queue for the last
        time."""
        if loop_id is not None:
            ctx = self._active_loops.get(loop_id)
            return [ctx] if ctx is not None and not ctx.steering_closed else []
        loops = [ctx for ctx in self._active_loops.values() if not ctx.steering_closed]
        if turn_id is not None:
            addressed = [ctx for ctx in loops if ctx.turn_id == turn_id]
        else:
            addressed = [ctx for ctx in loops if ctx.room_id == room_id]
        return addressed if isinstance(directive, Cancel) else addressed[-1:]

    def _drain_steering_queue(
        self, context: AIContext, loop_ctx: _ToolLoopContext
    ) -> tuple[AIContext, bool]:
        """Drain all pending steering directives, applying them to *context*.

        An injected message is the conversation's text: a copy of the turn's
        notes' header it holds is replaced (RFC §6.4).

        Returns:
            (updated_context, should_cancel)
        """
        before = (len(context.messages), context.system_prompt)
        should_cancel = False
        while not loop_ctx.steering_queue.empty():
            try:
                directive = loop_ctx.steering_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

            if isinstance(directive, Cancel):
                logger.info("Steering: cancel received — %s", directive.reason)
                should_cancel = True
            elif isinstance(directive, InjectMessage):
                logger.info("Steering: injecting %s message", directive.role)
                content = without_mark_copies(directive.content)
                context.messages.append(AIMessage(role=directive.role, content=content))
            elif isinstance(directive, UpdateSystemPrompt):
                logger.info("Steering: appending to system prompt")
                context = context.model_copy(
                    update={"system_prompt": (context.system_prompt or "") + directive.append}
                )

        loop_ctx.steering_pending.clear()
        if loop_ctx.round_guard is not None and before != (
            len(context.messages),
            context.system_prompt,
        ):
            loop_ctx.round_guard.reset()
            loop_ctx.force_stop = False
        return context, should_cancel
