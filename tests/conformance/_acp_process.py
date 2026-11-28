"""The runner's fixture ACP agent, a process an ACP channel spawns from its
command (README, "Scripted ACP agents", ``acp.process``).

Started as ``python _acp_process.py <report path> <fixture spec as JSON>
[args...]``, it speaks ACP on its stdin and stdout, JSON-RPC one message per
line, written at the wire's level as the scripted agent is: it answers
``initialize`` with the client's protocol version, ``authenticate``,
``session/new`` (``session-1``, ``session-2``...) and ``session/close``, and
each ``session/prompt`` with one ``agent_message_chunk`` of the spec's
``says``, then ``end_turn``; it takes ``session/cancel`` and answers any
other request ``method_not_found``. It appends to its report, one JSON line
each, its start (the arguments it received after its own and the variables
of its environment the spec names), each message it received, and its exit.
"""

from __future__ import annotations

import json
import os
import signal
import sys
from pathlib import Path
from typing import Any


def _report(path: Path, line: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as report:
        report.write(json.dumps(line) + "\n")


def _send(message: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def _answer(message: dict[str, Any], spec: dict[str, Any], sessions: list[int]) -> Any:
    """The result of a request, or ``None`` for a method this agent does not take."""
    method = message["method"]
    params = message.get("params") or {}
    if method == "initialize":
        return {
            "protocolVersion": params.get("protocolVersion"),
            "agentCapabilities": {"sessionCapabilities": {"close": {}}},
        }
    if method in ("authenticate", "session/close"):
        return {}
    if method == "session/new":
        sessions[0] += 1
        return {"sessionId": f"session-{sessions[0]}"}
    if method == "session/prompt":
        _send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": params["sessionId"],
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": spec["says"]},
                    },
                },
            }
        )
        return {"stopReason": "end_turn"}
    return None


def _serve(report: Path, spec: dict[str, Any]) -> None:
    sessions = [0]
    for line in sys.stdin:
        if not line.strip():
            continue
        message = json.loads(line)
        if "method" not in message:
            continue
        _report(
            report,
            {"event": "received", "method": message["method"], "params": message.get("params")},
        )
        if "id" not in message:
            continue
        result = _answer(message, spec, sessions)
        if result is None:
            error = {
                "code": -32601,
                "message": "Method not found",
                "data": {"method": message["method"]},
            }
            _send({"jsonrpc": "2.0", "id": message["id"], "error": error})
        else:
            _send({"jsonrpc": "2.0", "id": message["id"], "result": result})


def _terminated(_signal: int, _frame: Any) -> None:
    """A stop that terminates the process still reports its exit."""
    raise SystemExit(0)


def main() -> None:
    report = Path(sys.argv[1])
    spec = json.loads(sys.argv[2])
    env = {name: os.environ.get(name) for name in spec["env"]}
    _report(report, {"event": "start", "argv": sys.argv[3:], "env": env})
    signal.signal(signal.SIGTERM, _terminated)
    try:
        _serve(report, spec)
    finally:
        _report(report, {"event": "exit"})


if __name__ == "__main__":
    main()
