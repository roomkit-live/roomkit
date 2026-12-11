"""Scripted audio focus: roomkit's own AudioFocus over a scripted ducking
provider that records each call as it begins, raises where the scenario says
and holds a call until the scenario releases it (roomkit-specs
``conformance/README.md``, "Scripted audio focus"; RFC §12.13).
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from roomkit.voice import AudioFocus, AudioFocusConfig, DuckingProvider
from tests.conformance._calls import UnreadableError

if TYPE_CHECKING:
    from roomkit import RoomKit
    from tests.conformance._harness import Harness


class ScriptedFocusError(Exception):
    """A scripted provider's call the scenario makes fail."""


class ScriptedDucking(DuckingProvider):
    def __init__(self, fails: Mapping[str, list[int]], holds: Mapping[str, list[int]]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._fails = {kind: set(numbers) for kind, numbers in fails.items()}
        self._holds = {kind: set(numbers) for kind, numbers in holds.items()}
        self._counts: Counter[str] = Counter()
        self._recorded = asyncio.Event()
        self._held: asyncio.Event | None = None

    async def lower(self, level_db: float, fade_ms: int) -> None:
        await self._call("lower", {"level_db": level_db, "fade_ms": fade_ms})

    async def restore(self, fade_ms: int) -> None:
        await self._call("restore", {"fade_ms": fade_ms})

    async def close(self) -> None:
        await self._call("close", {})

    async def _call(self, kind: str, arguments: dict[str, Any]) -> None:
        self._counts[kind] += 1
        number = self._counts[kind]
        self.calls.append({"call": kind, **arguments})
        self._recorded.set()
        if number in self._holds.get(kind, ()):
            self._held = asyncio.Event()
            await self._held.wait()
        if number in self._fails.get(kind, ()):
            raise ScriptedFocusError(f"scripted {kind} {number} refused")

    def release(self) -> None:
        if self._held is None or self._held.is_set():
            raise UnreadableError("focus.release: the provider holds no call")
        self._held.set()

    def release_all(self) -> None:
        if self._held is not None:
            self._held.set()

    async def until_called(self, count: int) -> None:
        while len(self.calls) < count:
            self._recorded.clear()
            await self._recorded.wait()


class _Focus:
    def __init__(self, focus: AudioFocus, provider: ScriptedDucking) -> None:
        self.focus = focus
        self.provider = provider


class AudioFocuses:
    """The scenario's focuses, by id, and their calls run in the background."""

    def __init__(self) -> None:
        self._focuses: dict[str, _Focus] = {}

    async def call(self, spec: Mapping[str, Any]) -> Any:
        name = spec["call"]
        if name == "focus.create":
            self._create(spec)
            return None
        entry = self._focuses.get(spec["focus_id"])
        if entry is None:
            raise UnreadableError(f"{name}: no focus {spec['focus_id']!r}")
        focus = entry.focus
        match name:
            case "focus.request" | "focus.abandon" | "focus.close":
                return await self._run(entry, spec)
            case "focus.until_called":
                await entry.provider.until_called(spec["calls"])
                return None
            case "focus.release":
                entry.provider.release()
                return None
            case "focus.read":
                return {
                    "holders": focus.holders,
                    "lowered": focus.lowered,
                    "error": focus.error,
                    "calls": list(entry.provider.calls),
                }
        raise UnreadableError(f"unknown focus call {name}")

    def _create(self, spec: Mapping[str, Any]) -> None:
        provider = ScriptedDucking(spec.get("fails", {}), spec.get("holds", {}))
        options = {key: spec[key] for key in ("level_db", "fade_ms") if key in spec}
        # Neither named: the focus's own default configuration (RFC §12.13).
        config = AudioFocusConfig(**options) if options else None
        self._focuses[spec["focus_id"]] = _Focus(AudioFocus(provider, config), provider)

    async def _run(self, entry: _Focus, spec: Mapping[str, Any]) -> Any:
        focus = entry.focus
        match spec["call"]:
            case "focus.request":
                return {"lowered": await focus.request(spec["holder"])}
            case "focus.abandon":
                await focus.abandon(spec["holder"])
            case _:
                await focus.close()
        return None

    def close(self) -> None:
        """Lets a call a scenario left held return, so that nothing waits past the run."""
        for entry in self._focuses.values():
            entry.provider.release_all()


FOCUS_ARGUMENTS = {
    "focus.create": {"focus_id", "level_db", "fade_ms", "fails", "holds"},
    "focus.request": {"focus_id", "holder"},
    "focus.abandon": {"focus_id", "holder"},
    "focus.close": {"focus_id"},
    "focus.until_called": {"focus_id", "calls"},
    "focus.release": {"focus_id"},
    "focus.read": {"focus_id"},
}


async def focus_call(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    return await harness.focus.call(spec)


FOCUS_CALLS = dict.fromkeys(FOCUS_ARGUMENTS, focus_call)
