"""Broken server scripts cannot pass as sanitized registry errors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.conformance._calls import UnreadableError
from tests.conformance._harness import Harness
from tests.conformance._skill_files import SessionFiles
from tests.conformance._skill_registry_shape import registry_problems


@pytest.mark.parametrize(
    "update",
    [
        {"servers": []},
        *[
            {"servers": {"remote": {"replies": [], "approvals": value}}}
            for value in [None, True, [1], [{}], [{"error": 1}], [{"error": "x", "extra": 1}]]
        ],
        {"servers": {"remote": {"replies": [], "reply": {}}}},
        {"servers": {"remote": {"replies": [], "extensions": {"skills": None}}}},
        {"servers": {"remote": {"replies": [{"method": "skills/list", "result": {}}]}}},
        {
            "servers": {
                "remote": {
                    "replies": [
                        {"method": "skills/list", "params": {}, "result": {}, "error": "x"}
                    ]
                }
            }
        },
        {"operations": []},
        {"operations": [{"method": "unknown"}]},
        {"operations": [{"method": "add_mcp_server", "server": "remote"}]},
        {"operations": [{"method": "copy", "target": "copy", "marks": 1}]},
        {"operations": [{"method": "copy", "target": "copy", "names": "all"}]},
        {"operations": [{"method": "snapshot", "hidden": True}]},
        {"operations": [{"method": "install_channel", "channel": None}]},
        {"operations": [{"method": "install_channel", "channel": {"id": "agent"}}]},
        {"operations": [{"method": "install_channel", "channel": {"model": {}, "skills": []}}]},
        {"operations": [{"method": "room_call", "action": None}]},
        {"files": []},
        {"files": {"../outside": "text"}},
        {"files": {"/etc/skill": "text"}},
        {"files": {"a/./b": "text"}},
        {"files": {"a": 1}},
        {"files": {"a": {"link": ""}}},
        {"files": {"a": {"link": "b", "mode": 1}}},
        {"files": {"skills/a": {"link": "../../outside"}}},
        {"files": {"a": {"link": "/etc"}}},
        {"operations": [{"method": "discover"}]},
        {"operations": [{"method": "discover", "directories": "skills"}]},
        {"operations": [{"method": "discover", "directories": ["../skills"]}]},
        {"operations": [{"method": "discover", "directories": ["a"], "strict": 1}]},
        {"operations": [{"method": "register"}]},
        {"operations": [{"method": "register", "skill_dir": "a/../b"}]},
        {"operations": [{"method": "get_metadata"}]},
        {"operations": [{"method": "get_unavailable_reason", "name": 1}]},
        {"operations": [{"method": "closed_tool_names", "activated": "a"}]},
        {
            "files": {"a/b/SKILL.md": "x"},
            "operations": [{"method": "register", "skill_dir": "a/c"}],
        },
        {"files": {"a/b/SKILL.md": "x"}, "operations": [{"method": "register", "skill_dir": "x"}]},
        {"files": {"a": {"link": "b"}, "a/x.md": "text", "b/y.md": "text"}},
    ],
)
def test_malformed_registry_controls_are_refused(update: dict[str, Any]) -> None:
    spec = {"servers": {}, "operations": [{"method": "snapshot"}], **update}
    assert registry_problems(spec, "skill_registry_session")


def test_a_link_may_climb_out_of_a_skill_but_not_out_of_the_session() -> None:
    files = {"skills/a/references/x.md": {"link": "../../../outside/x.md"}, "outside/x.md": "x"}
    spec = {"servers": {}, "files": files, "operations": [{"method": "snapshot"}]}
    assert registry_problems(spec, "skill_registry_session") == []
    files["skills/a/references/y.md"] = {"link": "../../../../x.md"}
    assert registry_problems(spec, "skill_registry_session")


@pytest.mark.parametrize(
    "replies",
    [
        [],
        [{"method": "another", "params": {}, "result": {}}],
        [{"method": "skills/list", "params": {"cursor": "wrong"}, "result": {}}],
        [
            {"method": "skills/list", "params": {}, "result": {"skills": []}},
            {"method": "skills/list", "params": {}, "result": {"skills": []}},
        ],
    ],
)
async def test_wrong_server_scripts_fail_outside_expected_product_errors(
    replies: list[dict[str, Any]],
) -> None:
    scenario = {
        "steps": [
            {
                "call": "skill_registry_session",
                "servers": {"remote": {"replies": replies}},
                "operations": [{"method": "add_mcp_server", "server": "remote", "label": "docs"}],
            }
        ]
    }
    problems = await Harness(scenario).run()
    assert any("the runner cannot read the call" in problem for problem in problems)


@pytest.mark.parametrize(
    "operations",
    [
        [{"method": "snapshot", "registry": "missing"}],
        [{"method": "add_mcp_server", "server": "missing", "label": "docs"}],
        [{"method": "copy", "target": "main"}],
    ],
)
async def test_unknown_fixture_objects_are_not_sdk_refusals(
    operations: list[dict[str, Any]],
) -> None:
    scenario = {
        "steps": [{"call": "skill_registry_session", "servers": {}, "operations": operations}]
    }
    problems = await Harness(scenario).run()
    assert any("the runner cannot read the call" in problem for problem in problems)


async def test_a_refusal_cannot_pass_as_an_expected_null_result() -> None:
    path = Path(__file__).parent / "scenarios/served-skills/only-full-copies-fetch-unlisted.json"
    scenario = json.loads(path.read_text())
    scenario["steps"][0]["expect"]["result"]["results"][3] = {"status": "ok", "result": None}
    problems = await Harness(scenario).run()
    assert any("status" in problem for problem in problems)


async def test_a_sanitized_load_error_cannot_hide_a_wrong_resource_request() -> None:
    path = Path(__file__).parent / "scenarios/served-skills/load-refuses-size.json"
    scenario = json.loads(path.read_text())
    scenario["steps"][0]["servers"]["remote"]["replies"][1]["method"] = "wrong/read"
    problems = await Harness(scenario).run()
    assert any("the runner cannot read the call" in problem for problem in problems)


async def test_approval_exhaustion_cannot_hide_behind_an_execution_refusal() -> None:
    path = Path(__file__).parent / "scenarios/served-skills/execution-absent-approval.json"
    scenario = json.loads(path.read_text())
    scenario["steps"][0]["servers"]["remote"]["approvals"] = []
    problems = await Harness(scenario).run()
    assert any("the runner cannot read the call" in problem for problem in problems)


def test_a_link_that_leads_out_through_another_fails_the_session() -> None:
    # Each target stays inside as spelt; r climbs out only through a/b/c/d.
    files = {"a/b/c/d": {"link": "../.."}, "r": {"link": "a/b/c/d/../../.."}}
    assert (
        registry_problems(
            {"servers": {}, "files": files, "operations": [{"method": "snapshot"}]}, "s"
        )
        == []
    )
    with pytest.raises(UnreadableError, match="files.r: the link leads to nothing files wrote"):
        SessionFiles(files)
