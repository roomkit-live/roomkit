"""The thread an MCP tool's output schema is read and its result checked on.

Each takes as long as the schema and the result make it, seconds for some
shapes, so each runs off the event loop, and the loop, with every
conversation on it, goes on meanwhile. The work goes through a queue to one
thread, started once per process: the loop only hands it over and awaits its
outcome, never starting a thread per call. One thread, so that a check
waits for those queued before it: a second thread would let a quick check
pass a slow one, but under the GIL two checks hold the loop back three to
four times as long (24 concurrent checks of 50 ms each: the loop late by
20 ms at most with one thread, by 80 ms with two), and give their first
result later. The thread is the process's: in a process running several
event loops, their checks wait for one another too (how long a check may
take is RMK-2336's to bound).

``jsonschema`` reads by recursion, and on Python 3.12 and 3.13 only the
recursion limit stops it, not the stack left: on a thread whose stack ends
first, a result that raised ``RecursionError`` (``Invalid schema``) on the
event loop's thread crashes the process. A result nested past the default
limit through an ``anyOf`` takes about 700 KiB of stack (x86-64), and a new
thread gets the platform's stack unless the process set one: the main
thread's limit on glibc (8 MiB by default), 16 MiB from CPython on macOS,
the executable's on Windows (2 MB for ``python.exe``, as its main thread),
but 128 KiB on musl. So the thread is started with a stack of known size.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import functools
import logging
import os
import queue
import threading
from collections.abc import Callable
from typing import Any

logger = logging.getLogger("roomkit.tools.mcp")

_STACK_SIZE = 16 * 1024 * 1024
"""The stack the thread gets at least: what CPython gives every thread on
macOS, the main one included, so that the default recursion limit comes
before the stack's end; more than the main thread's on Linux and Windows."""

type _Job = tuple[concurrent.futures.Future[Any], contextvars.Context, Callable[[], Any]]


class _Worker:
    """The thread taking the work from a queue, started at the first job."""

    def __init__(self) -> None:
        self._jobs: queue.SimpleQueue[_Job] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def submit(self, job: _Job) -> None:
        """Queue *job* for the thread, started first when none runs: one
        that cannot start fails the job and is tried again at the next, one
        that ended is replaced."""
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                # Other code changing threading.stack_size at this same
                # instant can leave the process at 16 MiB: at most once per
                # process, unless the thread ends.
                self._thread = _start(self._take_jobs)
        self._jobs.put(job)

    def _take_jobs(self) -> None:
        while True:
            try:
                _run(self._jobs.get())
            except BaseException:
                # A job's own error is its caller's (_run): what gets here
                # reached the thread itself, which goes on to the next job.
                logger.exception("MCP check thread: a job ended outside its work")


def _run(job: _Job) -> None:
    outcome, context, work = job
    if not outcome.set_running_or_notify_cancel():
        # Its caller was cancelled while it waited: nothing runs.
        return
    try:
        outcome.set_result(context.run(work))
    except BaseException as error:
        # Raised in the caller, as asyncio.to_thread raises it.
        outcome.set_exception(error)


def _start(take_jobs: Callable[[], None]) -> threading.Thread:
    """Start *take_jobs* on a daemon thread with :data:`_STACK_SIZE` of
    stack, or the process's own size for new threads when it is larger. A
    daemon thread: the interpreter's exit does not wait for a check to end.
    The size is the process's, set for this start and set back after it,
    unless other code set its own meanwhile."""
    previous = threading.stack_size(_STACK_SIZE)
    wanted = max(previous, _STACK_SIZE)
    try:
        if wanted != _STACK_SIZE:
            threading.stack_size(wanted)
        thread = threading.Thread(target=take_jobs, name="roomkit-mcp-check", daemon=True)
        thread.start()
    finally:
        meanwhile = threading.stack_size(previous)
        if meanwhile != wanted:
            threading.stack_size(meanwhile)
    return thread


_worker = _Worker()


def _forget_worker() -> None:
    """In a child process forked from this one, which has none of its
    threads: its own starts at its first job."""
    global _worker
    _worker = _Worker()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_worker)


async def off_loop[**P, T](work: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """``work(*args, **kwargs)`` run on the thread, which the caller awaits,
    in the caller's context.

    A caller cancelled while its work waits in the queue runs nothing. A
    thread cannot be stopped: work already running when its caller is
    cancelled runs to its end, and its outcome is dropped.
    """
    outcome: concurrent.futures.Future[T] = concurrent.futures.Future()
    job = functools.partial(work, *args, **kwargs)
    _worker.submit((outcome, contextvars.copy_context(), job))
    return await asyncio.wrap_future(outcome)
