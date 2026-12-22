"""Per-room async locking with LRU eviction."""

from __future__ import annotations

import asyncio
import contextvars
import logging
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import AsyncGenerator, Callable, Generator
from contextlib import (
    AbstractAsyncContextManager,
    AbstractContextManager,
    asynccontextmanager,
    contextmanager,
    nullcontext,
)
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from roomkit.core._nested_calls import NestedCall

logger = logging.getLogger("roomkit.locks")

# ContextVar tracking which rooms the current execution context holds locks
# for.  asyncio.gather() copies the parent context to child tasks, so
# children see the parent's held set and can re-enter without deadlocking.
_held_rooms: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar(
    "_room_locks_held", default=frozenset()
)


@dataclass
class _LockLease:
    manager: RoomLockManager
    room_id: str
    active: bool = True
    _ended: asyncio.Event | None = field(default=None, compare=False, repr=False)
    # Answers released by verification hooks in this locked section (§11.7.6).
    released_answers: tuple[asyncio.Event, ...] = field(default=(), compare=False, repr=False)

    def end(self) -> None:
        """The hold is over: revoked for every copy of the context, and the
        work waiting for its end woken."""
        self.active = False
        if self._ended is not None:
            self._ended.set()

    async def until_over(self) -> None:
        """Return once the hold is over."""
        if not self.active:
            return
        if self._ended is None:
            self._ended = asyncio.Event()
        await self._ended.wait()


@dataclass(eq=False, slots=True)
class _Call:
    running: bool = True
    task: asyncio.Task[Any] | None = None
    """The task the call runs in: a call into the room another task makes
    while it runs (a task it spawned) is nested under its section, which
    waits for it (:mod:`roomkit.core._nested_calls`)."""
    nested: set[NestedCall] = field(default_factory=set)
    """The calls its tasks nested under its section, not over yet."""
    lender: _Call | None = None
    """For a call a task of a hook's body nested under its section, the
    locks relent to it (:func:`relent_to`): that body's call."""
    _answered: asyncio.Event | None = field(default=None, repr=False)

    @property
    def answered(self) -> bool:
        """Whether the call is over, and the calls its tasks nested under its
        section too: a hook's outcome is handed on, or the hook given up (its
        timeout, its event's caller gone, the kit's close's cut)."""
        return not self.running and not self.nested

    def end(self) -> None:
        """The call is over: the locks lent to it are lent no more."""
        self.running = False
        self.wake()

    def wake(self) -> None:
        """Wake the work waiting for the call to be answered, once it is."""
        if self._answered is not None and self.answered:
            self._answered.set()

    async def until_over(self) -> None:
        """Return once the call is answered."""
        if self.answered:
            return
        if self._answered is None:
            self._answered = asyncio.Event()
        await self._answered.wait()


@dataclass(frozen=True, slots=True)
class _LentLease:
    """A lease lent to a call (a hook's body) while the call runs: a task the
    call spawned keeps a copy of the context, and finds the lease lent no
    more once the call is over, though the section holding the lock goes
    on."""

    lease: _LockLease | _LentLease
    call: _Call

    @property
    def manager(self) -> RoomLockManager:
        return self.lease.manager

    @property
    def room_id(self) -> str:
        return self.lease.room_id

    @property
    def active(self) -> bool:
        return self.call.running and self.lease.active


_held_leases: contextvars.ContextVar[tuple[_LockLease | _LentLease, ...]] = contextvars.ContextVar(
    "_room_lock_leases", default=()
)


def _has_room_lock(room_id: str, manager: RoomLockManager | None = None) -> bool:
    """Inherited context grants reentrancy only while its acquisition is live.

    Without *manager*, any room lock counts, never a lock of another kind (a
    delivery claim, a verification) whose key reads like a room id."""
    if isinstance(manager, ReleaseTolerantLockManager):
        manager = manager.inner
    return room_id in _held_rooms.get() and any(
        lease.active
        and lease.room_id == room_id
        and (lease.manager is manager if manager is not None else _locks_rooms(lease.manager))
        for lease in _held_leases.get()
    )


def _locks_rooms(manager: RoomLockManager) -> bool:
    """Whether *manager* holds room locks, not a kit's locks of another kind."""
    return not isinstance(manager, _KeySpace)


def _holds_a_room_lock(manager: RoomLockManager | None = None) -> bool:
    """Whether this context holds a live lock on any room of *manager*: a
    lock of another kind a shared manager holds, its key led by NUL, is no
    room's."""
    return any(
        _has_room_lock(room_id, manager)
        for room_id in _held_rooms.get()
        if not room_id.startswith(_OTHER_KIND)
    )


def unlocked_context() -> contextvars.Context:
    """A copy of the current context that holds no room lock: a task started
    in it from under a lock asks for the lock as any later caller does, and
    waits for its holder, never entering as the holder's reentrant child."""
    context = contextvars.copy_context()
    context.run(_held_rooms.set, frozenset())
    context.run(_held_leases.set, ())
    return context


@contextmanager
def lent_while_it_runs() -> Generator[_Call | None, None, None]:
    """Run a call (a hook's body) with the room locks this context holds lent
    to it while it runs (RFC §9.5.1 Reentrance, §13.5): a task it spawns,
    awaited or not, acts for it under them while it runs; once it is over,
    that task holds none of them, though the section that holds the lock
    goes on, and its calls into the room are new arrivals. The lending call,
    ``None`` when the context holds no lock: the calls its tasks nest under
    its section while it runs are noted on it, each lent the locks for as
    long as it runs (:func:`relent_to`), for the body's section to wait for
    (:mod:`roomkit.core._nested_calls`).

    A call made once it is over is an ordinary arrival, neither refused nor
    adopted: it waits for the lock the section holds. A later hook of the
    same pass that awaits the task therefore waits until its own timeout,
    which cancels the task it awaited unless it shields it."""
    leases = _held_leases.get()
    if not leases:
        yield None
        return
    call = _Call(task=asyncio.current_task())
    token = _held_leases.set(tuple(_LentLease(lease, call) for lease in leases))
    try:
        yield call
    finally:
        call.end()
        _held_leases.reset(token)


@contextmanager
def relent_to(call: _Call) -> Generator[None, None, None]:
    """Run a call into the room a task of *call* (a hook's body) nested
    under its section with the locks lent to *call* lent to it instead,
    for as long as it runs: it keeps them once the body is over, while a
    later call of that task finds them lent no more (RFC §9.5.1
    Reentrance)."""
    own = _Call(task=asyncio.current_task(), lender=call.lender or call)
    leases = tuple(
        _LentLease(lease.lease, own)
        if isinstance(lease, _LentLease) and lease.call is call
        else lease
        for lease in _held_leases.get()
    )
    token = _held_leases.set(leases)
    try:
        yield
    finally:
        own.end()
        _held_leases.reset(token)


def lent_call(room_id: str, manager: RoomLockManager) -> _Call | None:
    """The call (a hook's body) the room lock on *room_id* this context
    holds of *manager* is lent to, when the current task is another one, a
    task the call spawned (RFC §9.5.1 Reentrance): a call into the room it
    makes is nested under that call's section, which waits for it. ``None``
    for the call's own task, whose calls are the call's own work, and for a
    lock lent to no call."""
    if isinstance(manager, ReleaseTolerantLockManager):
        manager = manager.inner
    for lease in reversed(_held_leases.get()):
        if (
            isinstance(lease, _LentLease)
            and lease.active
            and lease.room_id == room_id
            and lease.manager is manager
        ):
            call = lease.call
            return call if call.task is not asyncio.current_task() else None
    return None


def held_lease(room_id: str, manager: RoomLockManager) -> _LockLease | None:
    """The hold of the room lock on *room_id* of *manager* this context holds
    a live lease on, also when it is lent to a call (a hook's body): the work
    under that lock is over with it (RFC §11.7.6). ``None`` when the context
    holds no such lock."""
    if not _has_room_lock(room_id, manager):
        return None
    if isinstance(manager, ReleaseTolerantLockManager):
        manager = manager.inner
    for lease in reversed(_held_leases.get()):
        if lease.active and lease.room_id == room_id and lease.manager is manager:
            while isinstance(lease, _LentLease):
                lease = lease.lease
            return lease
    return None


def lending_hook(room_id: str, manager: RoomLockManager) -> _Call | None:
    """The call (a hook's body) the room lock on *room_id* of *manager* this
    context holds is lent to, while it runs: what the context commits into
    the room then is that hook's work, whose delivery waits in the room's
    lane until the hook is answered (:attr:`_Call.answered`, RFC §9.5.1
    Reentrance). For a call a task of the body nested under its section,
    the body's. ``None`` when the context holds no such lock lent to a
    call that runs: the section's own work, a call made outside the lock."""
    if isinstance(manager, ReleaseTolerantLockManager):
        manager = manager.inner
    for lease in reversed(_held_leases.get()):
        if (
            isinstance(lease, _LentLease)
            and lease.active
            and lease.room_id == room_id
            and lease.manager is manager
        ):
            return lease.call.lender or lease.call
    return None


@contextmanager
def _mark_room_locked(manager: RoomLockManager, room_id: str) -> Generator[None, None, None]:
    lease = _LockLease(manager, room_id)
    rooms_token = _held_rooms.set(_held_rooms.get() | {room_id})
    leases_token = _held_leases.set((*_held_leases.get(), lease))
    try:
        yield
    finally:
        # Children keep copies of the context, but share this revocable lease.
        lease.end()
        _held_leases.reset(leases_token)
        _held_rooms.reset(rooms_token)


@asynccontextmanager
async def track_host_room_lock(
    manager: RoomLockManager, room: str, acquire: AbstractAsyncContextManager[object]
) -> AsyncGenerator[None, None]:
    """Make a provider's room lock reentrant for calls into RoomKit (RFC §13.5).

    Pass the context manager that acquires the lock on entry and releases
    it on exit. A nested call for the same manager and room skips both
    operations while the original acquisition is live. Child tasks inherit
    that permission only until the outer block exits.

    Use this inside ``RoomLockManager.locked``. The backend remains responsible
    for cancellation-safe acquisition and release.
    """
    if _has_room_lock(room, manager):
        yield
        return
    async with acquire:
        with _mark_room_locked(manager, room):
            yield


class RoomLockManager(ABC):
    """Abstract base for per-room locking.

    Implement this to plug in any locking backend (Redis, Postgres
    advisory locks, etc.).  The library ships with ``InMemoryLockManager``
    for single-process deployments.

    Use :func:`track_host_room_lock` around the backend acquisition.
    Implementations should be **reentrant** within the same execution
    context (including child tasks spawned by ``asyncio.gather``): if
    a coroutine already holds the lock for a room and awaits code that
    tries to acquire the same room lock, the inner acquisition must
    succeed without deadlocking.  This is required because tool handlers
    (e.g. handoff) may update room state while the inbound pipeline
    already holds the room lock.
    """

    @abstractmethod
    @asynccontextmanager
    async def locked(self, room_id: str) -> AsyncGenerator[None, None]:
        """Acquire an exclusive lock for *room_id*.

        Acquisition MUST be cancellation-safe: the inbound pipeline bounds the
        wait with ``process_timeout`` (RFC §13.6), so a caller that gives up
        queueing is cancelled here. An implementation that leaves the lock
        taken, or a reference held, on cancellation strands the room — every
        later event for it queues behind a lock nobody owns.
        """
        yield  # pragma: no cover

    async def close(self) -> None:
        """Release any resources held by the lock manager (e.g. a connection
        pool). Called by ``RoomKit.close()``. Default is a no-op; overrides
        MUST be idempotent."""
        return None

    def _key_space(self, kind: str) -> RoomLockManager:
        """The locks of *kind* the kit takes from this manager besides its
        rooms' (``"delivery"``: a room's delivery claim; ``"verification"``:
        an identity's verification). A manager shared across processes holds
        them among its rooms' keys, each key led by a NUL character, which
        no room id holds (``create_room`` refuses one, RFC §13.5)."""
        return _NulLedKeys(self)


class InMemoryLockManager(RoomLockManager):
    """In-process per-room asyncio locks with LRU eviction.

    Reentrant within the same execution context: if the current context
    already holds the lock for a given room (including child tasks
    spawned by ``asyncio.gather``), ``locked()`` yields immediately
    instead of deadlocking.

    Suitable for single-process deployments.  For multi-process or
    distributed setups, provide a custom ``RoomLockManager`` backed by
    Redis, Postgres advisory locks, or similar.
    """

    def __init__(self, max_locks: int = 1024) -> None:
        self._locks: OrderedDict[str, asyncio.Lock] = OrderedDict()
        self._refcounts: dict[str, int] = {}
        self._max_locks = max_locks
        self._mgr_lock = asyncio.Lock()
        self._key_spaces: dict[str, _KeySpace] = {}

    def _get_lock(self, room_id: str) -> asyncio.Lock:
        if room_id in self._locks:
            self._locks.move_to_end(room_id)
            self._refcounts[room_id] = self._refcounts.get(room_id, 0) + 1
            return self._locks[room_id]

        lock = asyncio.Lock()
        self._locks[room_id] = lock
        self._refcounts[room_id] = 1
        self._evict()
        return lock

    def _release_ref(self, room_id: str) -> None:
        """Decrement the reference count for a room lock."""
        count = self._refcounts.get(room_id, 0) - 1
        if count <= 0:
            self._refcounts.pop(room_id, None)
        else:
            self._refcounts[room_id] = count

    def _evict(self) -> None:
        if len(self._locks) <= self._max_locks:
            return
        to_remove: list[str] = []
        for key, lock in self._locks.items():
            if len(self._locks) - len(to_remove) <= self._max_locks:
                break
            if not lock.locked() and self._refcounts.get(key, 0) <= 0:
                to_remove.append(key)
        for key in to_remove:
            self._locks.pop(key)
            self._refcounts.pop(key, None)

    @asynccontextmanager
    async def locked(self, room_id: str) -> AsyncGenerator[None, None]:
        """Acquire the lock for a room (reentrant via ContextVar)."""
        async with track_host_room_lock(self, room_id, self._acquire(room_id)):
            yield

    @asynccontextmanager
    async def _acquire(self, room_id: str) -> AsyncGenerator[None, None]:
        async with self._mgr_lock:
            lock = self._get_lock(room_id)
        try:
            async with lock:
                yield
        finally:
            async with self._mgr_lock:
                self._release_ref(room_id)

    @property
    def size(self) -> int:
        """Return the number of locks currently held."""
        return len(self._locks)

    def _key_space(self, kind: str) -> RoomLockManager:
        """A map of its own for the locks of *kind*, shared by every kit that
        shares this manager: no room id, whatever it reads, names one of
        their keys (RFC §13.5). A subclass that takes its locks its own way
        (``locked`` overridden) is asked for every kind, as a shared
        manager is."""
        if type(self).locked is not InMemoryLockManager.locked:
            return super()._key_space(kind)
        space = self._key_spaces.get(kind)
        if space is None:
            space = self._key_spaces[kind] = _KeySpace(self._max_locks)
        return space


class _KeySpace(InMemoryLockManager):
    """An in-memory manager's locks of one kind other than its rooms'."""


# What leads the key of a lock of another kind than a room's in a shared
# manager: no room id holds it.
_OTHER_KIND = "\x00"


class _NulLedKeys(RoomLockManager):
    """A shared manager's locks of a kind other than its rooms': the same
    manager, each key led by a NUL character (``\x00__delivery__:r1``,
    ``\x00verification:org-a:alice``)."""

    def __init__(self, inner: RoomLockManager) -> None:
        self.inner = inner

    @asynccontextmanager
    async def locked(self, room_id: str) -> AsyncGenerator[None, None]:
        async with self.inner.locked(f"{_OTHER_KIND}{room_id}"):
            yield

    async def close(self) -> None:
        """The shared manager is closed as the room locks' manager."""
        return None


# The failed releases met by the operation that set the list (RFC §13.5).
_release_failures: contextvars.ContextVar[list[Exception] | None] = contextvars.ContextVar(
    "_room_lock_release_failures", default=None
)


@contextmanager
def collecting_release_failures() -> Generator[list[Exception], None, None]:
    """Collect the failed releases of the room locks taken within, so that
    the operation can report them (RFC §13.5)."""
    failures: list[Exception] = []
    token = _release_failures.set(failures)
    try:
        yield failures
    finally:
        _release_failures.reset(token)


def failed_release() -> Exception | None:
    """The first failed release the collecting operation met so far, if any."""
    failures = _release_failures.get()
    return failures[0] if failures else None


class ReleaseTolerantLockManager(RoomLockManager):
    """The kit's hold on a lock manager: a release that fails changes
    nothing the locked section decided or wrote (RFC §13.5).

    The failure is logged and handed to the operation collecting it, never
    raised: an event committed stays committed, a refusal stays a refusal.
    A failure met inside the section stays the one raised. What a failed
    release leaves behind is the wrapped manager's to recover; the next
    section asks it for the lock again.
    """

    def __init__(
        self,
        inner: RoomLockManager,
        waiting: Callable[[str], AbstractContextManager[None]] | None = None,
    ) -> None:
        self.inner = inner
        # Around each wait for a lock: the kit's close cuts a call waiting
        # for its room's lock at once (RFC §12.10.4).
        self._waiting = waiting or (lambda _room_id: nullcontext())

    @asynccontextmanager
    async def locked(self, room_id: str) -> AsyncGenerator[None, None]:
        lock = self.inner.locked(room_id)
        # A lock this context holds already, of any kind, is no wait: asked
        # of the manager that marks it, under the key it holds.
        manager, key = self.inner, room_id
        if isinstance(manager, _NulLedKeys):
            manager, key = manager.inner, f"{_OTHER_KIND}{room_id}"
        held = _has_room_lock(key, manager)
        with nullcontext() if held else self._waiting(room_id):
            await lock.__aenter__()
        try:
            yield
        except BaseException as exc:
            try:
                await lock.__aexit__(type(exc), exc, exc.__traceback__)
            except Exception as release_error:
                # A cancellation met while releasing is the caller's, not a
                # failed release: it is raised, as on the normal path.
                if release_error is not exc:
                    _log_failed_release(room_id, release_error)
            raise
        try:
            await lock.__aexit__(None, None, None)
        except Exception as release_error:
            _log_failed_release(room_id, release_error)
            failures = _release_failures.get()
            if failures is not None:
                failures.append(release_error)

    async def close(self) -> None:
        await self.inner.close()

    async def _close_bounded(self) -> None:
        """The inner manager's close as the kit's close runs it: bounded when
        it offers that (RFC §12.10.4), else its own."""
        await close_bounded(self.inner)


class RoomLocks(ReleaseTolerantLockManager):
    """The kit's hold on its rooms' locks: a room id holding a NUL
    character takes none, wherever the id came from (a room written to the
    store straight, a router's answer), since a NUL leads the keys of the
    kit's other locks in a shared manager (RFC §13.5)."""

    @asynccontextmanager
    async def locked(self, room_id: str) -> AsyncGenerator[None, None]:
        if _OTHER_KIND in room_id:
            raise ValueError("A room id holds no NUL character")
        async with super().locked(room_id):
            yield


async def close_bounded(resource: Any) -> None:
    """Close *resource* (a store, a lock manager) as the kit's close does:
    through its bounded close when it offers one, which gives its
    connections still in use a moment, then terminates them; else through
    its own ``close()``, on its own budget (RFC §12.10.4)."""
    bounded = getattr(resource, "_close_bounded", None)
    await (bounded() if bounded is not None else resource.close())


def _log_failed_release(room_id: str, error: BaseException) -> None:
    logger.warning("Releasing the lock of room %s failed: %r", room_id, error)
