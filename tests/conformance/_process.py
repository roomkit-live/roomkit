"""What the runner's fixture processes report (README, "Scripted ACP agents",
``process``; "Scripted agents", ``mcp_servers``).

A fixture process is given the path of its report as its first own
argument, and appends to it one JSON line each: its start, with the
arguments it received after its own and the variables of its environment
the scenario names; each request the run reads of it; and its exit.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

EXIT_WAIT_S = 5.0
"""How long a fixture process is waited for to end, once its owner closed."""


class ProcessReports:
    """The reports of a run's fixture processes, each under its name."""

    def __init__(self) -> None:
        self._directory: Path | None = None
        self._paths: list[Path] = []
        self._processes: dict[str, Path] = {}
        self._servers: dict[str, Path] = {}

    def report(self, name: str, *, process: bool, server: bool) -> str:
        """The report path of the fixture named *name*: an ACP channel's id,
        an MCP server's label. A *process* one is read as
        ``expect.processes``, a *server*'s calls as ``expect.mcp_calls`` and
        its listings as ``expect.mcp_listings``."""
        if self._directory is None:
            self._directory = Path(tempfile.mkdtemp(prefix="roomkit-conformance-"))
        path = self._directory / f"{len(self._paths)}.jsonl"
        self._paths.append(path)
        if process:
            self._processes[name] = path
        if server:
            self._servers[name] = path
        return str(path)

    def received(self, path: str) -> list[dict[str, Any]]:
        """What the fixture agent reporting to *path* received: ``acp_wire``."""
        return [
            {"method": line["method"], "params": line["params"]}
            for line in _lines(Path(path))
            if line["event"] == "received"
        ]

    async def observe(
        self,
    ) -> tuple[dict[str, list[Any]], dict[str, list[Any]], dict[str, int]]:
        """``processes``, ``mcp_calls`` and ``mcp_listings``, once every
        process that started ended or :data:`EXIT_WAIT_S` passed."""
        deadline = time.monotonic() + EXIT_WAIT_S
        while time.monotonic() < deadline and not all(
            _ended(_lines(path)) for path in self._processes.values()
        ):
            await asyncio.sleep(0.02)
        processes = {name: _starts(_lines(path)) for name, path in self._processes.items()}
        calls = {
            name: [
                {"name": line["name"], "arguments": line["arguments"], "_meta": line["_meta"]}
                for line in _lines(path)
                if line["event"] == "call"
            ]
            for name, path in self._servers.items()
        }
        listings = {
            name: sum(1 for line in _lines(path) if line["event"] == "list")
            for name, path in self._servers.items()
        }
        return processes, calls, listings

    def close(self) -> None:
        """Remove the reports."""
        if self._directory is not None:
            shutil.rmtree(self._directory, ignore_errors=True)
            self._directory = None


def _lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _ended(lines: list[dict[str, Any]]) -> bool:
    """Whether each start of the process is followed by its exit."""
    open_starts = 0
    for line in lines:
        if line["event"] == "start":
            open_starts += 1
        elif line["event"] == "exit":
            open_starts = max(open_starts - 1, 0)
    return open_starts == 0


def _starts(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each start, in order: ``{argv, env, exited}``."""
    starts: list[dict[str, Any]] = []
    for line in lines:
        if line["event"] == "start":
            starts.append({"argv": line["argv"], "env": line["env"], "exited": False})
        elif line["event"] == "exit" and starts:
            starts[-1]["exited"] = True
    return starts
