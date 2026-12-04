"""Circuit breaker for provider fault isolation."""

from __future__ import annotations

from collections.abc import Callable

from roomkit import _clock


class CircuitBreaker:
    """Simple circuit breaker (closed → open → half-open → closed).

    * **Closed** — requests flow normally.
    * **Open** — all requests fail immediately (after *failure_threshold* consecutive failures).
    * **Half-open** — after *recovery_timeout* seconds, allow one probe request.

    The recovery timeout is measured on roomkit's clock (``roomkit._clock``),
    the real one unless a test installed its own.

    **Concurrency note:** This implementation relies on the CPython single-threaded
    asyncio model. State mutations in ``allow_request``, ``record_success``, and
    ``record_failure`` contain no ``await`` between the check and the set, making
    them atomic within a single event-loop iteration. No additional locking is
    required as long as all callers run in the same event loop.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        *,
        on_state_change: Callable[[str], None] | None = None,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._recovery_timeout = recovery_timeout
        self._failure_count: int = 0
        self._opened_at: float | None = None
        self._half_open_probe: object | None = None
        # RFC §13.1 MUST: opening (and closing again) is an observable
        # transition, not a private detail. The breaker reports the edge; the
        # owner decides how to publish it.
        self._on_state_change = on_state_change

    def _notify(self, state: str) -> None:
        if self._on_state_change is None:
            return
        self._on_state_change(state)

    # -- State queries --

    @property
    def is_open(self) -> bool:
        """True when the breaker is fully open (not half-open)."""
        if self._opened_at is None:
            return False
        elapsed = _clock.monotonic() - self._opened_at
        return elapsed < self._recovery_timeout

    @property
    def is_half_open(self) -> bool:
        """True when recovery timeout has elapsed and a probe is allowed."""
        if self._opened_at is None:
            return False
        return (_clock.monotonic() - self._opened_at) >= self._recovery_timeout

    @property
    def is_closed(self) -> bool:
        return self._opened_at is None

    def allow_request(self) -> bool:
        """Return True if a request should be attempted."""
        allowed, _ = self._acquire_request()
        return allowed

    def _acquire_request(self) -> tuple[bool, object | None]:
        """Admit the request and identify any half-open probe it owns."""
        if self.is_closed:
            return True, None
        if self.is_half_open and self._half_open_probe is None:
            probe = object()
            self._half_open_probe = probe
            return True, probe
        return False, None

    def _release_probe(self, probe: object | None) -> None:
        """A request that ends with a refusal saying nothing about the provider
        gives its own probe back: one refused before sending, for want of a
        recipient, and one its provider answered with a final refusal
        (``retryable=False``). A half-open breaker stays half-open, and the
        next request is its probe (RFC §13.1)."""
        if probe is not None and probe is self._half_open_probe:
            self._half_open_probe = None

    # -- Recording --

    def record_success(self) -> None:
        """Record a successful call — resets the breaker to closed."""
        was_tripped = self._opened_at is not None
        self._failure_count = 0
        self._opened_at = None
        self._half_open_probe = None
        if was_tripped:
            self._notify("closed")

    def record_failure(self) -> None:
        """Record a failed call — may trip the breaker open."""
        self._failure_count += 1
        if self._failure_count >= self._failure_threshold:
            was_tripped = self._opened_at is not None
            self._opened_at = _clock.monotonic()
            self._half_open_probe = None
            if not was_tripped:
                self._notify("open")

    # -- Reset --

    def reset(self) -> None:
        """Manually close the breaker."""
        self._failure_count = 0
        self._opened_at = None
        self._half_open_probe = None
