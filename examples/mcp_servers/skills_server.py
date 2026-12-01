"""A tiny MCP server serving one skill it does not list, over stdio, for
examples/mcp_skill_by_uri.py.

It declares the MCP Skills extension (``io.modelcontextprotocol/skills``):
``skills/list`` answers no skill, ``skills/get`` answers for
``skill://refunds/SKILL.md``, whose bytes it serves as a resource, and its
instructions point to that URI. A listing may be partial or empty: a host
reaches such a skill by the URI it is given.

    python examples/mcp_servers/skills_server.py   # speaks MCP on stdin/stdout
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

from mcp.server import MCPServer
from mcp.server.context import ServerRequestContext
from mcp.server.extension import Extension, MethodBinding
from mcp.shared.exceptions import MCPError
from mcp.types import PaginatedRequestParams, RequestParams

SKILL_URI = "skill://refunds/SKILL.md"
DESCRIPTION = "Handle a customer's refund request"
SKILL_MD = (
    f"---\nname: refunds\ndescription: {DESCRIPTION}\n---\n\n"
    "Ask for the order number, then confirm the refund in one sentence.\n"
)
INVALID_PARAMS = -32602
CACHE = {"ttlMs": 0, "cacheScope": "public"}


class GetSkillParams(RequestParams):
    uri: str


def _entry() -> dict[str, Any]:
    raw = SKILL_MD.encode("utf-8")
    return {
        "uri": SKILL_URI,
        "frontmatter": {"name": "refunds", "description": DESCRIPTION},
        "resources": [
            {
                "uri": SKILL_URI,
                "digest": f"sha256:{hashlib.sha256(raw).hexdigest()}",
                "size": len(raw),
            }
        ],
    }


class Skills(Extension):
    identifier = "io.modelcontextprotocol/skills"

    def methods(self) -> Sequence[MethodBinding]:
        return (
            MethodBinding("skills/list", PaginatedRequestParams, self._list),
            MethodBinding("skills/get", GetSkillParams, self._get),
        )

    async def _list(self, ctx: ServerRequestContext[Any, Any], params: Any) -> dict[str, Any]:
        return {"skills": [], **CACHE}

    async def _get(
        self, ctx: ServerRequestContext[Any, Any], params: GetSkillParams
    ) -> dict[str, Any]:
        if params.uri != SKILL_URI:
            raise MCPError(INVALID_PARAMS, f"No skill is served at {params.uri}")
        return {"skill": _entry(), **CACHE}


server = MCPServer(
    "shop",
    instructions=f"For a refund, load the skill {SKILL_URI}.",
    extensions=[Skills()],
    log_level="WARNING",  # logs to our stderr
)


@server.resource(SKILL_URI, mime_type="text/markdown")
def skill_md() -> str:
    return SKILL_MD


if __name__ == "__main__":
    server.run("stdio")
