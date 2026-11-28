"""Exercise public registry operations on scripted MCP skill-server replies."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from roomkit.skills import MCPSkill, Skill, SkillError, SkillMetadata, SkillRegistry
from roomkit.skills.mcp import ServedOrigin
from tests.conformance._calls import UnreadableError, register_channel
from tests.conformance._skill_files import SessionFiles
from tests.conformance._skill_registry_shape import registry_problems
from tests.conformance._skill_server import ScriptedSkillServer

if TYPE_CHECKING:
    from roomkit import RoomKit
    from tests.conformance._calls import Call
    from tests.conformance._harness import Harness


def _skill(skill: Skill | None) -> Any:
    if skill is None:
        return None
    value: dict[str, Any] = {
        "metadata": asdict(skill.metadata),
        "instructions": skill.instructions,
        "has_scripts": skill.has_scripts,
        "references": skill.list_references(),
    }
    if isinstance(skill, MCPSkill):
        value |= {
            "origin": skill.origin,
            "uri": skill.held.uri,
            "read_total": skill.read_total,
            "files": {name: content.hex() for name, content in skill.files.items()},
            "retirements": skill.retirements,
        }
    return value


def _origin(origin: ServedOrigin | None, servers: Mapping[str, ScriptedSkillServer]) -> Any:
    if origin is None:
        return None
    return {
        "label": origin.label,
        "server": next(name for name, server in servers.items() if origin.server is server),
        "allow_dynamic": origin.allow_dynamic,
        "approve_execution": origin.approve_execution is not None,
        "execution_tools": list(origin.execution_tools),
    }


def _metadata(metadata: SkillMetadata | None) -> Any:
    return None if metadata is None else asdict(metadata)


def _snapshot(registry: SkillRegistry) -> dict[str, Any]:
    return {
        "metadata": [asdict(item) for item in registry.all_metadata()],
        "skill_names": registry.skill_names,
        "listed_names": registry.listed_names,
        "skill_count": registry.skill_count,
        "has_entries": registry.has_entries,
        "has_served": registry.has_served,
        "unavailable_skills": registry.unavailable_skills,
        "execution_tool_patterns": sorted(registry.execution_tool_patterns),
        "gated_tool_names": sorted(registry.gated_tool_names()),
        "manifest": registry.to_prompt_xml(),
    }


class RegistrySession:
    """Each operation selects a real registry; copies retain their real catalogue."""

    def __init__(self, servers: Mapping[str, Mapping[str, Any]], files: Mapping[str, Any]) -> None:
        self.servers = {name: ScriptedSkillServer(spec) for name, spec in servers.items()}
        self.registries = {"main": SkillRegistry()}
        self.files = SessionFiles(files)

    def _local_calls(
        self, registry: SkillRegistry, operation: Mapping[str, Any]
    ) -> dict[str, Callable[[], Any]]:
        """A host's own skills, read from the session's directory."""
        name = operation.get("name", "")
        strict = {"strict": operation["strict"]} if "strict" in operation else {}
        return {
            "discover": lambda: registry.discover(
                *(self.files.path(item) for item in operation["directories"]), **strict
            ),
            "register": lambda: asdict(registry.register(self.files.path(operation["skill_dir"]))),
            "get_metadata": lambda: _metadata(registry.get_metadata(name)),
            "get_unavailable_reason": lambda: registry.get_unavailable_reason(name),
            "closed_tool_names": lambda: sorted(
                registry.closed_tool_names(operation.get("activated", []))
            ),
        }

    def _add_mcp_server(self, registry: SkillRegistry, operation: Mapping[str, Any]) -> Any:
        server = self.servers[operation["server"]]
        return registry.add_mcp_server(
            server,
            operation["label"],
            allow_dynamic=operation.get("allow_dynamic", False),
            execution_tools=operation.get("execution_tools", []),
            approve_execution=server.approve if server.approval_answers is not None else None,
        )

    def _copy(self, registry: SkillRegistry, operation: Mapping[str, Any]) -> None:
        target = operation["target"]
        if target in self.registries:
            raise UnreadableError(f"duplicate skill registry {target}")
        self.registries[target] = registry.copy(
            operation.get("names"), marks=operation.get("marks", True)
        )

    async def operation(
        self,
        operation: Mapping[str, Any],
        kit: RoomKit | None = None,
        harness: Harness | None = None,
    ) -> dict[str, Any]:
        registry = self.registries.get(operation.get("registry", "main"))
        if registry is None:
            raise UnreadableError("unknown skill registry")
        method = operation["method"]
        if method in {"install_channel", "room_call"}:
            return await _channel_operation(registry, operation, kit, harness)
        if method == "add_mcp_server" and operation["server"] not in self.servers:
            raise UnreadableError("unknown skill server")
        try:
            value = self._calls(registry, operation)[method]()
            if inspect.isawaitable(value):
                value = await value
        except (SkillError, KeyError, OSError) as error:
            if (refusal := _refusal(error, operation, registry)) is None:
                raise
            return refusal
        if method in {"get_skill", "load_skill"}:
            value = _skill(value)
        return {"status": "ok", "result": value}

    def _calls(
        self, registry: SkillRegistry, operation: Mapping[str, Any]
    ) -> dict[str, Callable[[], Any]]:
        """Each registry operation as a public call of *registry*."""
        name = operation.get("name", "")
        return {
            "add_mcp_server": lambda: self._add_mcp_server(registry, operation),
            "load_skill": lambda: registry.load_skill(name),
            "get_skill": lambda: registry.get_skill(name),
            "read_file": lambda: registry.read_file(name, operation["filename"]),
            "is_served": lambda: registry.is_served(name),
            "origin": lambda: _origin(registry.origin(name), self.servers),
            "copy": lambda: self._copy(registry, operation),
            "mark_unavailable": lambda: registry.mark_unavailable(name, operation["reason"]),
            "mark_unlisted": lambda: registry.mark_unlisted(name),
            "snapshot": lambda: _snapshot(registry),
        } | self._local_calls(registry, operation)


async def _channel_operation(
    registry: SkillRegistry,
    operation: Mapping[str, Any],
    kit: RoomKit | None,
    harness: Harness | None,
) -> dict[str, Any]:
    """A channel installed with *registry*, or a call of the room it serves."""
    if kit is None or harness is None:
        raise UnreadableError("channel operation requires the scenario runtime")
    if operation["method"] == "install_channel":
        register_channel(kit, harness, operation["channel"], skills=registry)
        return {"status": "ok", "result": None}
    result = await harness.invoke(operation["action"], {})
    await harness.idle()
    return {"status": "ok", "result": result}


def _refusal(
    error: Exception, operation: Mapping[str, Any], registry: SkillRegistry
) -> dict[str, Any] | None:
    """The product error *operation* answered, or ``None`` for one that is
    the runner's own failure."""
    if isinstance(error, SkillError):
        return {"status": "error", "error": type(error).__name__, "message": str(error)}
    name = operation.get("name", "")
    if operation["method"] != "read_file":
        return None
    if isinstance(error, KeyError):
        if error.args != (name,):
            return None
        return {"status": "error", "error": "KeyError", "message": name}
    if registry.is_served(name):
        return None
    # A host's skill's reference read from the filesystem (README).
    kind = "FileNotFoundError" if isinstance(error, FileNotFoundError) else "OSError"
    return {"status": "error", "error": kind, "message": str(error)}


async def session(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> dict[str, Any]:
    """Calls use public SDK methods; every unexpected fixture interaction fails."""
    if problems := registry_problems(spec, "skill_registry_session"):
        raise UnreadableError("; ".join(problems))
    state = RegistrySession(spec["servers"], spec.get("files", {}))
    try:
        results = [
            await state.operation(operation, kit, harness) for operation in spec["operations"]
        ]
    finally:
        state.files.close()
        problems = [problem for server in state.servers.values() for problem in server.finish()]
        if problems:
            raise UnreadableError("; ".join(problems))
    return {
        "results": results,
        "requests": {name: server.requests for name, server in state.servers.items()},
        "approvals": {name: server.approvals for name, server in state.servers.items()},
    }


SKILL_REGISTRY_CALLS: dict[str, Call] = {"skill_registry_session": session}
