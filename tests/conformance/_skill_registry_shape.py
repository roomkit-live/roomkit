"""Validate registry-session controls independently of expected product errors."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

SKILL_REGISTRY_ARGUMENTS = {"skill_registry_session": {"servers", "operations", "files"}}
OPERATIONS = {
    "add_mcp_server": {"server", "label", "allow_dynamic", "execution_tools"},
    "load_skill": {"name"},
    "get_skill": {"name"},
    "read_file": {"name", "filename"},
    "is_served": {"name"},
    "origin": {"name"},
    "copy": {"target", "names", "marks"},
    "mark_unavailable": {"name", "reason"},
    "mark_unlisted": {"name"},
    "snapshot": set(),
    "discover": {"directories", "strict"},
    "register": {"skill_dir"},
    "get_metadata": {"name"},
    "get_unavailable_reason": {"name"},
    "closed_tool_names": {"activated"},
    "install_channel": {"channel"},
    "room_call": {"action"},
}
_REQUIRED = {
    "add_mcp_server": {"server", "label"},
    "copy": {"target"},
    "read_file": {"name", "filename"},
    "mark_unavailable": {"name", "reason"},
    "discover": set(),
    "register": set(),
}


def _object(value: Any, allowed: set[str], path: str, found: list[str]) -> bool:
    if not isinstance(value, Mapping):
        found.append(f"{path}: expected an object")
        return False
    found.extend(f"{path}: unknown member {key}" for key in value.keys() - allowed)
    return True


def _operations(values: Any, path: str, found: list[str], made: set[str]) -> None:
    if not isinstance(values, list) or not values:
        found.append(f"{path}: expected nonempty operations")
        return
    for index, value in enumerate(values):
        at = f"{path}[{index}]"
        method = value.get("method") if isinstance(value, Mapping) else None
        if not isinstance(method, str) or method not in OPERATIONS:
            found.append(f"{at}: unknown registry operation")
            continue
        if method in {"install_channel", "room_call"}:
            key = "channel" if method == "install_channel" else "action"
            if not isinstance(value.get(key), Mapping):
                found.append(f"{at}.{key}: expected an object")
            if (
                method == "install_channel"
                and isinstance(value.get("channel"), Mapping)
                and (
                    not ({"model", "realtime"} & set(value.get("channel", {})))
                    or "skills" in value.get("channel", {})
                    or "skills" in value.get("channel", {}).get("realtime", {})
                )
            ):
                found.append(f"{at}: install requires a model or a realtime session, no skills")
        _object(value, {"method", "registry"} | OPERATIONS[method], at, found)
        required = _REQUIRED.get(method, {"name"} if "name" in OPERATIONS[method] else set())
        for key in required | ({"registry"} if "registry" in value else set()):
            if not isinstance(value.get(key), str):
                found.append(f"{at}.{key}: expected a string")
        _local_paths(value, at, found, made)
        for key in ("allow_dynamic", "marks", "strict"):
            if key in value and type(value[key]) is not bool:
                found.append(f"{at}.{key}: expected a boolean")
        for key in ("execution_tools", "names", "activated"):
            if key in value and (
                not isinstance(value[key], list)
                or not all(isinstance(item, str) for item in value[key])
            ):
                found.append(f"{at}.{key}: expected a string list")


def path_problem(value: Any) -> str | None:
    """Why *value* names no path of the session's directory, or ``None``."""
    if not isinstance(value, str) or not value:
        return "expected a relative path"
    if value.startswith("/") or any(part in ("", ".", "..") for part in value.split("/")):
        return f"{value!r}: expected a relative path without . or .. segments"
    return None


def _made(files: Any) -> set[str]:
    """The directories ``files`` makes: each one that holds one of its paths."""
    if not isinstance(files, Mapping):
        return set()
    return {
        "/".join(parts[:end])
        for name in files
        if isinstance(name, str)
        for parts in [name.split("/")]
        for end in range(1, len(parts))
    }


def _local_paths(value: Mapping[str, Any], at: str, found: list[str], made: set[str]) -> None:
    """A local operation's paths: ``directories`` a list of them, any of which
    may not be there, and ``skill_dir`` a directory ``files`` makes, so that a
    misspelt one fails here rather than as the refusal a scenario expects."""
    if value.get("method") == "discover":
        directories = value.get("directories")
        if not isinstance(directories, list):
            found.append(f"{at}.directories: expected a list of paths")
            return
        found.extend(f"{at}.directories: {p}" for d in directories if (p := path_problem(d)))
    if value.get("method") != "register":
        return
    skill_dir = value.get("skill_dir")
    if problem := path_problem(skill_dir):
        found.append(f"{at}.skill_dir: {problem}")
    elif skill_dir not in made:
        found.append(f"{at}.skill_dir: {skill_dir!r} names no directory files makes")


def _leaves(name: str, target: str) -> bool:
    """Whether the link *name* to *target* leads out of the session's directory."""
    if target.startswith("/"):
        return True
    depth = name.count("/")
    for part in target.split("/"):
        if part == "..":
            depth -= 1
            if depth < 0:
                return True
        elif part not in ("", "."):
            depth += 1
    return False


def files_problems(files: Any, path: str) -> list[str]:
    """A session's ``files``: relative paths to a text or to ``{link: target}``,
    a target that never leaves the session's directory."""
    if not isinstance(files, Mapping):
        return [f"{path}: expected an object"]
    found: list[str] = []
    links = {name for name, content in files.items() if isinstance(content, Mapping)}
    for name, content in files.items():
        if problem := path_problem(name):
            found.append(f"{path}: {problem}")
            continue
        if _made({name: None}) & links:
            found.append(f"{path}.{name}: the path passes through a link")
        if isinstance(content, str):
            continue
        if (
            not isinstance(content, Mapping)
            or set(content) != {"link"}
            or not isinstance(content["link"], str)
            or not content["link"]
        ):
            found.append(f"{path}.{name}: expected a text or {{link: target}}")
        elif _leaves(name, content["link"]):
            found.append(f"{path}.{name}: the link leaves the session's directory")
    return found


def _server(spec: Any, path: str, found: list[str]) -> None:
    if not _object(spec, {"extensions", "replies", "approvals"}, path, found):
        return
    extensions = spec.get("extensions", {})
    if not isinstance(extensions, Mapping) or not all(
        isinstance(value, Mapping) for value in extensions.values()
    ):
        found.append(f"{path}.extensions: expected extension objects")
    if "approvals" in spec:
        answers = spec["approvals"]
        if not isinstance(answers, list) or not all(
            type(answer) is bool
            or (
                isinstance(answer, Mapping)
                and set(answer) == {"error"}
                and isinstance(answer["error"], str)
            )
            for answer in answers
        ):
            found.append(f"{path}.approvals: expected booleans or error objects")
    replies = spec.get("replies")
    if not isinstance(replies, list):
        found.append(f"{path}.replies: expected a list")
        return
    for index, reply in enumerate(replies):
        at = f"{path}.replies[{index}]"
        if not _object(reply, {"method", "params", "result", "error"}, at, found):
            continue
        if not isinstance(reply.get("method"), str) or not isinstance(
            reply.get("params"), Mapping
        ):
            found.append(f"{at}: expected string method and object params")
        if len(reply.keys() & {"result", "error"}) != 1:
            found.append(f"{at}: exactly one result or error is required")
        if "error" in reply and not isinstance(reply["error"], str):
            found.append(f"{at}.error: expected a string")


def registry_problems(spec: Mapping[str, Any], path: str) -> list[str]:
    """Malformed fixture controls cannot become expected SDK refusals."""
    found: list[str] = []
    servers = spec.get("servers")
    if not isinstance(servers, Mapping):
        found.append(f"{path}.servers: expected an object")
    else:
        for name, server in servers.items():
            _server(server, f"{path}.servers.{name}", found)
    _operations(spec.get("operations"), f"{path}.operations", found, _made(spec.get("files")))
    if "files" in spec:
        found.extend(files_problems(spec["files"], f"{path}.files"))
    return found
