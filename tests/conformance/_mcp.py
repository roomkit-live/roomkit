"""A scripted agent's MCP servers (README, "Scripted agents", ``mcp_servers``).

Each server runs as a subprocess of the runner (``_mcp_server.py``) and is
reached through roomkit's own ``MCPToolProvider`` over stdio, connected
before the run, its tools listed then, and closed after it. Each reports
the calls it was sent; one served as the runner's fixture process
(``process``) also its start, with the scenario's arguments after its own,
and its exit (``tests.conformance._process``).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from roomkit.providers.ai.base import AITool
from roomkit.tools import MCPToolProvider
from roomkit.tools.compose import ToolHandler
from tests.conformance._process import ProcessReports

_SERVER = str(Path(__file__).with_name("_mcp_server.py"))

Connected = Sequence[tuple[Mapping[str, Any], MCPToolProvider]]
"""A channel's servers, each its spec and its connected provider, in order."""


class MCPServers:
    """Every setup channel's MCP providers, connected on one stack."""

    def __init__(self, reports: ProcessReports) -> None:
        self._stack = AsyncExitStack()
        self._reports = reports
        self.by_channel: dict[str, list[tuple[Mapping[str, Any], MCPToolProvider]]] = {}

    async def connect(self, channels: Sequence[Mapping[str, Any]]) -> None:
        """Start and connect the servers of each of *channels*, in order: an
        agent's, or a realtime channel's (README, "Scripted realtime sessions")."""
        for channel in channels:
            realtime = channel.get("realtime", {})
            for spec in [*channel.get("mcp_servers", []), *realtime.get("mcp_servers", [])]:
                label = spec.get("label")
                fixture = spec.get("process")
                report = self._reports.report(
                    label or "", process=fixture is not None, server=label is not None
                )
                # Written to a file: an argument holds 128 KiB at most.
                described = Path(f"{report}.spec.json")
                described.write_text(json.dumps(spec), encoding="utf-8")
                args = [_SERVER, report, str(described), *(fixture or {}).get("args", [])]
                provider = MCPToolProvider.from_command(
                    sys.executable,
                    args,
                    label=label,
                    propagate_trace_context=spec.get("propagate_trace_context", False),
                    protocol=spec.get("protocol", "auto"),
                )
                await self._stack.enter_async_context(provider)
                self.by_channel.setdefault(channel["id"], []).append((spec, provider))

    async def close(self) -> None:
        """Disconnect every provider and stop its server."""
        await self._stack.aclose()


def host_tools(servers: Connected) -> list[AITool | MCPToolProvider]:
    """What the agent is given for *servers*, in their order: a provider
    itself where it is a tool source (``declare: source``), else the
    definitions ``declared_tools`` gives for it."""
    given: list[AITool | MCPToolProvider] = []
    for spec, provider in servers:
        if spec.get("declare") == "source":
            given.append(provider)
        else:
            given.extend(declared_tools([(spec, provider)]))
    return given


def declared_tools(servers: Connected) -> list[AITool]:
    """The definitions the agent declares for *servers*, as each ``declare``
    says: the provider's own, under their aliases, or none; a tool source
    declares its own, turn by turn (``tool_sources``)."""
    tools: list[AITool] = []
    for spec, provider in servers:
        declare = spec.get("declare", "bare")
        for tool in provider.get_tools():
            if declare == "bare":
                tools.append(tool)
            elif declare == "aliases":
                alias = f"mcp__{spec['label']}__{tool.name}"
                tools.append(tool.model_copy(update={"name": alias}))
    return tools


def declared_dicts(servers: Connected) -> list[dict[str, Any]]:
    """The declarations a realtime channel or a conference gives *servers*,
    as dicts, each as ``declare`` says (``declared_tools``)."""
    return [
        {"name": tool.name, "description": tool.description, "parameters": tool.parameters}
        for tool in declared_tools(servers)
    ]


def tool_handlers(servers: Connected) -> list[ToolHandler]:
    """Each server's tool handler, in the chain's order: a tool source's is
    the agent's to compose."""
    return [
        provider.as_tool_handler(gate_discovery=spec.get("gate_discovery", True))
        for spec, provider in servers
        if spec.get("declare") != "source"
    ]
