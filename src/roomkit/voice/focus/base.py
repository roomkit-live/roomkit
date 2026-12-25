"""Audio focus: who wants the other applications lowered, and the provider that lowers them.

A local transport (one that captures from and plays to the devices of the machine
it runs on) shares them with every other application there. The audio focus lowers
those applications while a voice session lasts and brings them back when it ends
(RFC §12.13). The framework decides when; a :class:`DuckingProvider` does it on
its platform.
"""

from __future__ import annotations

import asyncio
import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

logger = logging.getLogger("roomkit.voice.focus")

MIN_LEVEL_DB = -60.0
MAX_FADE_MS = 5000


class DuckingProvider(ABC):
    """Lowers every other application's output on its platform (RFC §12.13).

    A provider never lowers the process it runs in (the agent's own voice), and
    what it lowered comes back when that process ends, even without
    :meth:`restore` or :meth:`close`. One that cannot lower the others raises
    from :meth:`lower` before it changes any output.

    :class:`AudioFocus` calls it one call at a time.
    """

    @property
    def name(self) -> str:
        """Name reported in logs."""
        return type(self).__name__

    @abstractmethod
    async def lower(self, level_db: float, fade_ms: int) -> None:
        """Lower the others to ``level_db``, fading over ``fade_ms``.

        Raises when they cannot be lowered: no permission, no means on this
        platform.
        """

    @abstractmethod
    async def restore(self, fade_ms: int) -> None:
        """Bring the others back to their own level, fading over ``fade_ms``."""

    async def close(self) -> None:  # noqa: B027 - optional hook, nothing to release by default
        """Release the provider's resources."""


@dataclass(frozen=True)
class AudioFocusConfig:
    """How far the others are lowered, and how fast (RFC §12.13)."""

    level_db: float = -15.0
    """The others' level while lowered, in dB: from -60 to 0."""

    fade_ms: int = 300
    """How long each fade lasts, in milliseconds: from 0 to 5000."""

    def __post_init__(self) -> None:
        level = self.level_db
        if (
            isinstance(level, bool)
            or not isinstance(level, int | float)
            or not math.isfinite(level)
            or not MIN_LEVEL_DB <= level <= 0.0
        ):
            raise ValueError(f"level_db must be a finite number from -60 to 0, not {level!r}")
        fade = self.fade_ms
        if isinstance(fade, bool) or not isinstance(fade, int) or not 0 <= fade <= MAX_FADE_MS:
            raise ValueError(f"fade_ms must be a whole number from 0 to 5000, not {fade!r}")


class AudioFocus:
    """The other applications lowered while one holder at least holds the focus.

    Each holder is a name: a session's id, ``"wake-word"``, the application's.
    The first request lowers the others, the abandon of the last brings them
    back. A provider's failure fails no request and no abandon: it is kept in
    :attr:`error`, and the session goes on at the others' own level.

    The focus belongs to one event loop: call it from that loop only.

    Example::

        from roomkit_providers.local_audio import LocalAudioBackend

        focus = AudioFocus(provider, AudioFocusConfig(level_db=-20))
        backend = LocalAudioBackend(audio_focus=focus)
        ...
        await focus.request("wake-word")   # the phrase was heard
        ...                                  # the session's transport holds it too
        await focus.abandon("wake-word")
    """

    def __init__(
        self,
        provider: DuckingProvider,
        config: AudioFocusConfig | None = None,
    ) -> None:
        self._provider = provider
        self._config = config if config is not None else AudioFocusConfig()
        self._holders: list[str] = []
        self._lowered = False
        # A lowering failed during this hold: not tried again until no holder remains.
        self._failed = False
        self._error: str | None = None
        self._closed = False
        # The one task that calls the provider, until it matches what the holders want.
        self._worker: asyncio.Task[None] | None = None

    @property
    def config(self) -> AudioFocusConfig:
        """The level and fade the others are lowered with."""
        return self._config

    @property
    def provider(self) -> DuckingProvider:
        """The provider that lowers the others."""
        return self._provider

    @property
    def holders(self) -> list[str]:
        """Who holds the focus, in the order they first requested it."""
        return list(self._holders)

    @property
    def lowered(self) -> bool:
        """Whether the others are lowered."""
        return self._lowered

    @property
    def error(self) -> str | None:
        """Why the provider's last call failed; ``None`` when it succeeded."""
        return self._error

    async def request(self, holder: str) -> bool:
        """Hold the focus under ``holder``.

        Returns once the others are lowered (``True``) or their lowering failed
        (``False``). A holder that requests again still holds it once. Cancelled,
        the request leaves no hold. After :meth:`close`, holds nothing and
        returns ``False``.
        """
        if self._closed:
            return False
        if holder not in self._holders:
            self._holders.append(holder)
        try:
            await self._settled()
        except asyncio.CancelledError:
            # The caller gave up: nothing is held for it (RFC §12.13, Cancellation).
            self._drop(holder)
            self._kick()
            raise
        return self._lowered and holder in self._holders

    async def abandon(self, holder: str) -> None:
        """Stop holding the focus under ``holder``.

        The last holder's abandon brings the others back, and returns once they
        are. A holder that does not hold the focus changes nothing.
        """
        if holder not in self._holders:
            return
        self._drop(holder)
        await self._settled()

    async def close(self) -> None:
        """Drop every holder, bring the others back, then close the provider."""
        if self._closed:
            return
        self._closed = True
        self._holders.clear()
        self._failed = False
        await self._settled()
        try:
            await self._provider.close()
        except Exception:
            logger.warning(
                "Ducking provider %s failed to close", self._provider.name, exc_info=True
            )

    def _drop(self, holder: str) -> None:
        if holder in self._holders:
            self._holders.remove(holder)
        if not self._holders:
            # Released: the next request tries to lower again.
            self._failed = False

    def _kick(self) -> asyncio.Task[None]:
        if self._worker is None or self._worker.done():
            self._worker = asyncio.get_running_loop().create_task(
                self._settle(), name="roomkit-audio-focus"
            )
        return self._worker

    async def _settled(self) -> None:
        # Shielded: a caller cancelled mid-call never cuts the provider's call,
        # whose outcome the focus must know to bring the others back.
        await asyncio.shield(self._kick())

    async def _settle(self) -> None:
        """Call the provider, one call at a time, until it matches the holders."""
        config = self._config
        while True:
            held = bool(self._holders) and not self._closed
            if held and not self._lowered and not self._failed:
                try:
                    await self._provider.lower(config.level_db, config.fade_ms)
                except Exception as exc:
                    self._failed = True
                    self._error = _describe(exc)
                    logger.warning(
                        "Other applications not lowered by %s: %s",
                        self._provider.name,
                        self._error,
                    )
                else:
                    self._lowered = True
                    self._error = None
            elif not held and self._lowered:
                try:
                    await self._provider.restore(config.fade_ms)
                except Exception as exc:
                    self._error = _describe(exc)
                    logger.warning(
                        "Other applications not restored by %s: %s",
                        self._provider.name,
                        self._error,
                    )
                else:
                    self._error = None
                self._lowered = False
            else:
                return


def _describe(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__
