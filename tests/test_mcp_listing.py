"""What MCPToolProvider lists, and when (RFC §21.2), against a real HTTP server.

The server counts every ``tools/list`` a client sends (its own cache refresh is
not one) and pages its listing two tools at a time, so the tests read what
crosses the wire rather than what the provider believes it did.
"""

from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
import textwrap
import threading
import time
import urllib.request
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import jsonschema
import jsonschema.exceptions
import mcp.types as mt
import pytest

from roomkit.core.exceptions import UnservedToolCallError
from roomkit.tools import _mcp_check_budget, _mcp_check_text, _mcp_check_thread
from roomkit.tools._mcp_output_schema import read_schema
from roomkit.tools._mcp_result import check_structured_content
from roomkit.tools.mcp import _MAX_LIST_PAGES, MCPToolProvider, _definition, _list_tools

pytest.importorskip("mcp.server.mcpserver")

_SERVER = textwrap.dedent(
    """\
    import sys
    from pydantic import BaseModel
    from starlette.responses import PlainTextResponse
    from mcp.server import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import (
        CallToolRequestParams,
        CallToolResult,
        ListToolsResult,
        PaginatedRequestParams,
        TextContent,
    )

    server = MCPServer("roomkit-listing-test", log_level="WARNING")
    listings = 0
    PAGE = 2
    HIDDEN = {"unlisted"}


    class Count(BaseModel):
        n: int


    @server.tool()
    def add(a: int, b: int) -> int:
        \"\"\"Add two integers.\"\"\"
        return a + b


    @server.tool()
    def good_count() -> Count:
        \"\"\"A count that matches its output schema.\"\"\"
        return Count(n=1)


    @server.tool()
    def bad_count() -> Count:
        \"\"\"A count that breaks its output schema (see call below).\"\"\"
        return Count(n=0)


    @server.tool()
    def bare_count() -> Count:
        \"\"\"A count sent without structured content (see call below).\"\"\"
        return Count(n=0)


    @server.tool()
    def failed_count() -> Count:
        \"\"\"A count that fails: an error result carries no structured content.\"\"\"
        raise ToolError("no count")


    @server.tool()
    def unlisted() -> str:
        \"\"\"Served, but never named by tools/list.\"\"\"
        return "served"


    async def list_page(_ctx, params: PaginatedRequestParams) -> ListToolsResult:
        global listings
        tools = [t for t in await server.list_tools() if t.name not in HIDDEN]
        tools.sort(key=lambda t: t.name)
        listings += 1
        start = int(params.cursor) if params.cursor else 0
        end = start + PAGE
        return ListToolsResult(
            tools=tools[start:end], nextCursor=str(end) if end < len(tools) else None
        )


    # MCPServer checks a tool's result against its own model before it leaves:
    # these two answers go out as raw results, as a server that does not check.
    RAW = {
        "bad_count": CallToolResult(
            content=[TextContent(type="text", text="many")], structuredContent={"n": "many"}
        ),
        "bare_count": CallToolResult(content=[TextContent(type="text", text="1")]),
    }


    async def call(ctx, params: CallToolRequestParams) -> CallToolResult:
        if params.name in RAW:
            return RAW[params.name]
        # The server's own handling: a raised ToolError is an error result.
        return await server._handle_call_tool(ctx, params)


    server._lowlevel_server.add_request_handler("tools/list", PaginatedRequestParams, list_page)
    server._lowlevel_server.add_request_handler("tools/call", CallToolRequestParams, call)


    @server.custom_route("/listings", methods=["GET"])
    async def listings_route(request):
        return PlainTextResponse(str(listings))


    server.run(transport="streamable-http", port=int(sys.argv[1]))
    """
)

LISTED = ["add", "bad_count", "bare_count", "failed_count", "good_count"]


@pytest.fixture(scope="module")
def server_port(tmp_path_factory: pytest.TempPathFactory) -> Iterator[int]:
    script = tmp_path_factory.mktemp("mcp") / "listing_server.py"
    script.write_text(_SERVER)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    log = script.with_suffix(".log")
    with log.open("wb") as out:
        process = subprocess.Popen(
            [sys.executable, str(script), str(port)], stdout=out, stderr=out
        )
    try:
        _wait_listening(port, log)
        yield port
    finally:
        process.kill()  # a test server: nothing to shut down gracefully
        process.wait(timeout=10)


def _wait_listening(port: int, log: Path) -> None:
    for _ in range(500):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            return
        except OSError:
            time.sleep(0.02)
    pytest.fail(f"MCP server never listened:\n{log.read_text()}")


async def _listings(port: int) -> int:
    """How many ``tools/list`` requests clients have sent the server so far."""
    async with httpx.AsyncClient() as client:
        response = await client.get(f"http://127.0.0.1:{port}/listings")
    return int(response.text)


def _provider(port: int, **kwargs: Any) -> MCPToolProvider:
    return MCPToolProvider.from_url(f"http://127.0.0.1:{port}/mcp", **kwargs)


async def test_discovery_reads_every_page(server_port: int) -> None:
    before = await _listings(server_port)
    async with _provider(server_port) as mcp:
        assert mcp.tool_names == LISTED
    assert await _listings(server_port) - before == 3  # five tools, two a page


async def test_calls_never_list_again_listed_or_not(server_port: int) -> None:
    async with _provider(server_port) as mcp:
        handler = mcp.as_tool_handler(gate_discovery=False)
        before = await _listings(server_port)
        for _ in range(3):
            assert await mcp.call_tool("add", {"a": 1, "b": 2}) == "3"
            assert await mcp.call_tool("unlisted", {}) == "served"
            assert (await mcp.call_tool_result("good_count", {})).structured_content == {"n": 1}
            assert await handler("unlisted", {}) == "served"
        assert await _listings(server_port) == before


async def test_a_listed_tool_that_breaks_its_output_schema_fails(server_port: int) -> None:
    async with _provider(server_port) as mcp:
        with pytest.raises(RuntimeError, match="Invalid structured content returned by tool"):
            await mcp.call_tool_result("bad_count", {})
        with pytest.raises(RuntimeError, match="did not return structured content"):
            await mcp.call_tool_result("bare_count", {})


async def test_the_handler_fails_on_a_broken_result_too(server_port: int) -> None:
    async with _provider(server_port) as mcp:
        with pytest.raises(RuntimeError, match="Invalid structured content"):
            await mcp.as_tool_handler()("bad_count", {})


async def test_an_error_result_is_not_validated(server_port: int) -> None:
    async with _provider(server_port) as mcp:
        result = await mcp.call_tool_result("failed_count", {})
    assert result.is_error


async def test_a_tool_the_filter_hides_is_still_validated(server_port: int) -> None:
    """The schemas come from the whole listing: a host calls a tool the model
    never saw (an MCP App's app-only tool) and it is checked as before."""
    async with _provider(server_port, tool_filter=lambda name: name == "add") as mcp:
        assert mcp.tool_names == ["add"]
        with pytest.raises(RuntimeError, match="Invalid structured content"):
            await mcp.call_tool_result("bad_count", {})


async def test_without_discovery_the_connection_lists_nothing(server_port: int) -> None:
    before = await _listings(server_port)
    async with _provider(server_port, discover=False) as mcp:
        assert mcp.connected
        assert mcp.get_tools() == []
        assert mcp.tool_meta() == {}
        assert await mcp.call_tool("add", {"a": 2, "b": 2}) == "4"
        # Nothing was listed, so nothing is validated: the broken result passes.
        assert (await mcp.call_tool_result("bad_count", {})).structured_content == {"n": "many"}
    assert await _listings(server_port) == before


async def test_without_discovery_the_gated_handler_serves_no_name(server_port: int) -> None:
    async with _provider(server_port, discover=False) as mcp:
        with pytest.raises(UnservedToolCallError):
            await mcp.as_tool_handler()("add", {"a": 1, "b": 1})


_STDIO_SERVER = textwrap.dedent(
    """\
    from mcp.server import MCPServer

    server = MCPServer("roomkit-stdio-listing-test", log_level="WARNING")

    @server.tool()
    def echo(text: str) -> str:
        \"\"\"Say it back.\"\"\"
        return text

    server.run()
    """
)


async def test_from_command_connects_without_listing(tmp_path: Path) -> None:
    script = tmp_path / "stdio_server.py"
    script.write_text(_STDIO_SERVER)
    async with MCPToolProvider.from_command(sys.executable, [str(script)], discover=False) as mcp:
        assert mcp.get_tools() == []
        assert await mcp.call_tool("echo", {"text": "hi"}) == "hi"
    async with MCPToolProvider.from_command(sys.executable, [str(script)]) as mcp:
        assert mcp.tool_names == ["echo"]


def test_a_remote_ref_is_refused_without_being_fetched(monkeypatch: pytest.MonkeyPatch) -> None:
    fetched: list[Any] = []

    def offline(*args: Any, **kwargs: Any) -> Any:
        fetched.append(args)
        raise OSError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    schema = {"$ref": "https://schemas.invalid/count.json"}
    with pytest.raises(RuntimeError, match="Invalid schema for tool count"):
        check_structured_content("count", schema, SimpleNamespace(structured_content={"n": 1}))
    assert fetched == []


_N = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}


def _chain(length: int) -> dict[str, Any]:
    """A schema whose ``n`` reaches an integer through *length* references."""
    defs: dict[str, Any] = {f"d{i}": {"$ref": f"#/$defs/d{i + 1}"} for i in range(length)}
    defs[f"d{length}"] = {"type": "integer"}
    return {"$defs": defs, "properties": {"n": {"$ref": "#/$defs/d0"}}}


def _diamonds(levels: int) -> dict[str, Any]:
    """Each level applying the next twice: 2 ** (levels + 2) - 2 applications."""
    defs: dict[str, Any] = {
        f"l{i}": {"allOf": [{"$ref": f"#/$defs/l{i + 1}"}, {"$ref": f"#/$defs/l{i + 1}"}]}
        for i in range(levels)
    }
    defs[f"l{levels}"] = {"type": "object"}
    return {"$defs": defs, "$ref": "#/$defs/l0"}


# d applies itself twice at each member it steps into: by its pointer, and
# through an anchor. A result it holds stays valid.
_TWICE_PER_MEMBER = {
    "$defs": {
        "d": {"patternProperties": {"^x": {"allOf": [{"$ref": "#/$defs/d"}, {"$ref": "#twice"}]}}},
        "a": {"$anchor": "twice", "$ref": "#/$defs/d"},
    },
    "$ref": "#/$defs/d",
}


def _nested(depth: int, inner: Any) -> Any:
    for _ in range(depth):
        inner = {"x": inner}
    return inner


def _gathering_cycle(levels: int) -> dict[str, Any]:
    """Gatherers nested *levels* deep, the innermost applying them all again."""
    inner: dict[str, Any] = {
        "$anchor": f"a{levels}",
        "unevaluatedProperties": False,
        "allOf": [{"$ref": f"#a{i}"} for i in range(1, levels + 1)],
    }
    for i in range(levels - 1, 0, -1):
        inner = {"$anchor": f"a{i}", "unevaluatedProperties": False, "allOf": [inner]}
    return inner


# A strict extensible tree (2020-12): its nodes reached by $dynamicRef.
_STRICT_TREE = {
    "$id": "https://schemas.invalid/strict-tree",
    "$dynamicAnchor": "node",
    "$ref": "tree",
    "unevaluatedProperties": False,
    "$defs": {
        "tree": {
            "$id": "tree",
            "$dynamicAnchor": "node",
            "type": "object",
            "properties": {
                "data": True,
                "children": {"type": "array", "items": {"$dynamicRef": "#node"}},
            },
        }
    },
}


def _ref_to_a_dynamic_anchor(
    *, b: bool = False, root: bool = False, named: str | None = None, older_root: bool = False
) -> dict[str, Any]:
    """A schema whose ``p`` references c's ``n``, a ``$dynamicAnchor`` on a
    subschema typing a string, or gathering what it evaluates where it
    evaluates the member *named*: through b, which declares ``n`` too, or
    directly; the root declaring ``n`` too where asked, or written in
    2019-09, b and c in 2020-12."""
    uri = "https://schemas.invalid/"
    na: dict[str, Any] = {"$dynamicAnchor": "n", "type": "string"}
    p: dict[str, Any] = {"$ref": f"{uri}c#n"}
    if named is not None:
        na = {"$dynamicAnchor": "n", "properties": {named: True}}
        p["unevaluatedProperties"] = False
    defs: dict[str, Any] = {"c": {"$id": f"{uri}c", "$defs": {"na": na}}}
    if b:
        defs["b"] = {"$id": f"{uri}b", "$defs": {"na": {"$dynamicAnchor": "n"}}, **p}
        p = {"$ref": f"{uri}b"}
    schema: dict[str, Any] = {"$id": f"{uri}root", "$defs": defs, "properties": {"p": p}}
    if root:
        schema |= {"$dynamicAnchor": "n", "type": "object"}
    if older_root:
        schema["$schema"] = "https://json-schema.org/draft/2019-09/schema"
        for resource in defs.values():
            resource["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    return schema


def _landing(reference: str, *, dynamic: bool = False, past: bool = False) -> dict[str, Any]:
    """A schema whose ``p`` reaches r2's s through r: s's 2019-09
    ``$recursiveRef``, or 2020-12 ``$dynamicRef`` to ``n``, lands on r, which
    declares the anchor, as r2 does, where q holds *reference*. *past* puts
    b, which declares no anchor, between r and r2: the reference lands past
    it."""
    uri = "https://schemas.invalid/"
    anchor: dict[str, Any] = {"$dynamicAnchor": "n"} if dynamic else {"$recursiveAnchor": True}
    landing = {"$dynamicRef": "#n"} if dynamic else {"$recursiveRef": "#/$defs/x"}
    defs: dict[str, Any] = {
        "r": {
            "$id": f"{uri}r",
            **anchor,
            "properties": {"q": {"$ref": reference}},
            "x-data": 5,
            "$defs": {"m": {"$ref": f"{uri}b#/$defs/n" if past else f"{uri}r2#/$defs/s"}},
        },
        "r2": {"$id": f"{uri}r2", **anchor, "$defs": {"s": landing, "x": {}}},
    }
    if past:
        defs["b"] = {"$id": f"{uri}b", "$defs": {"n": {"$ref": f"{uri}r2#/$defs/s"}}}
    return {
        "$schema": f"https://json-schema.org/draft/{'2020-12' if dynamic else '2019-09'}/schema",
        "$defs": defs,
        "properties": {"p": {"$ref": f"{uri}r#/$defs/m"}},
    }


def _tree(depth: int) -> dict[str, Any]:
    node: dict[str, Any] = {"data": 1, "children": []}
    for _ in range(depth):
        node = {"data": 1, "children": [node]}
    return node


_RECORDS = {
    "type": "object",
    "properties": {
        "records": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "name": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["id", "name"],
            },
        }
    },
}
_TOO_COSTLY_RESULT = "Invalid schema for tool count: checking this result is too costly"
_TOO_COSTLY_SCHEMA = "Invalid schema for tool count: it is too costly to check"


_D7 = "http://json-schema.org/draft-07/schema#"
_ABSENT = {"$ref": "#/$defs/absent"}
_INVALID = "Invalid schema"

# Each output schema, the result checked against it, and the outcome: None
# for a success, else the start of the call's error (RK-21.2-062).
_READINGS = {
    "draft-4": ({"$schema": "http://json-schema.org/draft-04/schema#", **_N}, {"n": 1}, None),
    "draft-3": (
        {"$schema": "http://json-schema.org/draft-03/schema#", "type": "object"},
        {"n": 1},
        "Invalid schema for tool count: JSON Schema Draft 3 is not read",
    ),
    "draft-3-meta-schema-unreached": (
        {"properties": {"n": {"$ref": "http://json-schema.org/draft-03/schema#"}}},
        {},
        _INVALID,
    ),
    "unknown-dialect-as-2020-12": (
        {"$schema": "https://schemas.invalid/unknown", **_N},
        {},
        "Invalid structured content",
    ),
    # Read as 2020-12, prefixItems applies: a draft-07 reading would pass.
    "dialect-uri-not-exact": (
        {"$schema": _D7 + "#", "properties": {"p": {"prefixItems": [{"type": "integer"}]}}},
        {"p": ["x"]},
        "Invalid structured content",
    ),
    "local-pointer-unreached": ({"properties": {"n": _ABSENT}}, {}, _INVALID),
    "local-anchor-unreached": ({"properties": {"n": {"$ref": "#absent"}}}, {}, _INVALID),
    "dynamic-ref-unreached": ({"properties": {"n": {"$dynamicRef": "#/$defs/x"}}}, {}, _INVALID),
    "remote-pointer-unreached": (
        {"properties": {"n": {"$ref": "https://schemas.invalid/a#/$defs/x"}}},
        {},
        _INVALID,
    ),
    "definition-a-reference-reaches": (
        {"$defs": {"x": _ABSENT}, "properties": {"n": {"$ref": "#/$defs/x"}}},
        {},
        _INVALID,
    ),
    "embedded-document-a-reference-reaches": (
        {
            "$defs": {"e": {"$id": "inner", "properties": {"x": {"$ref": "#/nope"}}}},
            "properties": {"n": {"$ref": "inner"}},
        },
        {},
        _INVALID,
    ),
    "draft-7-schema-dependency-after-a-list": (
        {"$schema": _D7, "dependencies": {"a": ["b"], "c": {"$ref": "#/definitions/x"}}},
        {},
        _INVALID,
    ),
    "draft-7-mixed-dependencies": (
        {"$schema": _D7, "dependencies": {"a": {"required": ["n"]}, "b": ["n"]}, **_N},
        {"a": 1, "n": 1},
        None,
    ),
    "no-uri-reference-in-an-unused-definition": (
        {"$defs": {"u": {"$ref": "http://[::1"}}},
        {},
        _INVALID,
    ),
    "malformed-schema": ({"properties": [], "allOf": 5}, {}, _INVALID),
    # A whole document not held is read only where a result reaches it.
    "remote-document-unreached": (
        {"properties": {"n": {"$ref": "https://x.invalid/a"}}},
        {},
        None,
    ),
    "remote-document-empty-fragment": (
        {"properties": {"n": {"$ref": "https://x.invalid/a#"}}},
        {},
        None,
    ),
    "draft-3-meta-schema-in-an-unused-definition": (
        {"$defs": {"u": {"$ref": "http://json-schema.org/draft-03/schema#/properties"}}},
        {},
        _INVALID,
    ),
    "draft-3-named-in-a-subschema": (
        {"properties": {"n": {"$schema": "http://json-schema.org/draft-03/schema#"}}},
        {},
        _INVALID,
    ),
    "anchor-kept": (
        {"$defs": {"i": {"$anchor": "i", "type": "integer"}}, "properties": {"n": {"$ref": "#i"}}},
        {"n": 1},
        None,
    ),
    "anchor-broken": (
        {"$defs": {"i": {"$anchor": "i", "type": "integer"}}, "properties": {"n": {"$ref": "#i"}}},
        {"n": "x"},
        "Invalid structured content",
    ),
    # An empty fragment names the whole document, at every referencing the
    # mcp extra allows (RMK-2681).
    "root-reference-kept": (
        {"properties": {"child": {"$ref": "#"}, "n": {"type": "integer"}}},
        {"child": {"child": {"n": 1}}},
        None,
    ),
    "root-reference-broken": (
        {"properties": {"child": {"$ref": "#"}, "n": {"type": "integer"}}},
        {"child": {"child": {"n": "x"}}},
        "Invalid structured content",
    ),
    "dependencies-no-keyword-in-2020-12": ({"dependencies": {"a": ["b"]}}, {"a": 1}, None),
    "pointer-into-an-array-by-name": (
        {"allOf": [{"type": "object"}], "properties": {"n": {"$ref": "#/allOf/x"}}},
        {},
        _INVALID,
    ),
    "long-chain-unreached": (_chain(1500), {}, None),
    "dynamic-ref-not-read-before-2020-12": (
        {"$schema": _D7, "properties": {"n": {"$dynamicRef": "#/nope"}}},
        {},
        None,
    ),
    "recursive-ref-read-in-2019-09": (
        {
            "$schema": "https://json-schema.org/draft/2019-09/schema",
            "properties": {"n": {"$recursiveRef": "#/nope"}},
        },
        {},
        _INVALID,
    ),
    # Where the dialect applies no subschema to a result.
    "unused-definition-and-annotation": (
        {"$defs": {"x": _ABSENT}, "examples": [{"$ref": "#/nowhere"}]},
        {},
        None,
    ),
    "then-without-if": ({"then": _ABSENT}, {}, None),
    "content-schema": ({"properties": {"n": {"contentSchema": _ABSENT}}}, {}, None),
    "draft-7-siblings-of-a-ref": (
        {
            "$schema": _D7,
            "definitions": {"i": {"type": "integer"}},
            "properties": {"n": {"$ref": "#/definitions/i", "items": _ABSENT}},
        },
        {},
        None,
    ),
    # Exponential shapes fail far past any engine's budget, ordinary large
    # results pass; gatherers reaching a cycle fail as read (RMK-2336).
    "each-level-applying-the-next-twice": (_diamonds(16), {}, _TOO_COSTLY_RESULT),
    "a-recursion-applying-itself-twice-per-member": (
        _TWICE_PER_MEMBER,
        _nested(16, {}),
        _TOO_COSTLY_RESULT,
    ),
    "gatherers-in-a-cycle": (
        {"properties": {"q": _gathering_cycle(10)}},
        {"p": 1},
        _TOO_COSTLY_SCHEMA,
    ),
    "an-ordinary-large-result": (
        _RECORDS,
        {"records": [{"id": i, "name": "n", "tags": ["a", "b"]} for i in range(1000)]},
        None,
    ),
    "a-strict-dynamic-ref-tree-30-deep": (_STRICT_TREE, _tree(30), None),
    # A $ref naming a $dynamicAnchor resolves where it is written, whatever
    # resource of the dynamic scope declares the name too (RMK-2598).
    "a-ref-to-a-dynamic-anchor-its-referrer-declares-too": (
        _ref_to_a_dynamic_anchor(b=True),
        {"p": 5},
        "Invalid structured content",
    ),
    "a-ref-to-a-dynamic-anchor-the-outer-root-declares-too": (
        _ref_to_a_dynamic_anchor(root=True),
        {"p": "x"},
        None,
    ),
    "a-gathering-through-a-ref-to-a-dynamic-anchor": (
        _ref_to_a_dynamic_anchor(root=True, named="b"),
        {"p": {"b": 1}},
        None,
    ),
    "a-gathering-through-a-ref-to-a-dynamic-anchor-of-a-relative-resource-embedded-in-place": (
        {
            "$id": "r",
            "properties": {
                "p": {
                    "allOf": [
                        {
                            "$id": "e",
                            "$ref": "#n",
                            "$defs": {"na": {"$dynamicAnchor": "n", "properties": {"k": {}}}},
                        }
                    ],
                    "unevaluatedProperties": False,
                }
            },
        },
        {"p": {"k": 1}},
        None,
    ),
    "a-ref-to-a-dynamic-anchor-under-a-2019-09-root": (
        _ref_to_a_dynamic_anchor(b=True, older_root=True),
        {"p": 5},
        "Invalid structured content",
    ),
    "a-ref-to-a-dynamic-anchor-in-a-urn-resource": (
        {
            "$id": "urn:example:root",
            "$dynamicAnchor": "n",
            "not": {"type": "string"},
            "$defs": {
                "c": {
                    "$id": "urn:example:c",
                    "$defs": {"na": {"$dynamicAnchor": "n", "type": "string"}},
                    "properties": {"q": {"$ref": "#n"}},
                }
            },
            "properties": {"p": {"$ref": "urn:example:c"}},
        },
        {"p": {"q": "x"}},
        None,
    ),
    # A root without an identifier is in no dynamic scope, for a $dynamicRef
    # it writes itself too: it lands on the anchor named, in page.
    "a-dynamic-ref-written-in-a-root-without-an-identifier": (
        {
            "properties": {"p": {"$dynamicRef": "page#item"}},
            "$defs": {
                "item": {"$dynamicAnchor": "item", "type": "integer"},
                "page": {
                    "$id": "page",
                    "$defs": {"item": {"$dynamicAnchor": "item", "type": "string"}},
                },
            },
        },
        {"p": "x"},
        None,
    ),
    "a-cycle-an-if-keeps-the-result-out-of": (
        {
            "$defs": {"a": {"if": {"type": "string"}, "then": {"$ref": "#/$defs/a"}}},
            "properties": {"x": {"$ref": "#/$defs/a"}},
        },
        {"x": 1},
        None,
    ),
}


@pytest.mark.parametrize(("schema", "content", "outcome"), _READINGS.values(), ids=_READINGS)
def test_an_output_schema_is_read_as_roomkit_rs_reads_it(
    schema: dict[str, Any],
    content: dict[str, Any],
    outcome: str | None,
    request: pytest.FixtureRequest,
) -> None:
    result = SimpleNamespace(structured_content=content)
    if outcome is None:
        check_structured_content("count", schema, result)
        return
    # A check past its budget fails as soon past a small one.
    request.getfixturevalue("small_check_budget")
    with pytest.raises(RuntimeError, match=outcome):
        check_structured_content("count", schema, result)


# A reference that reaches no schema, the result checked, and why the call
# fails, in the words roomkit-rs gives too: the reference as written, or the
# URI of the document it names (RMK-2554, RMK-2569).
_UNREACHED = {
    "a-pointer-naming-nothing": (
        {"allOf": [{"$ref": "#/$defs/nope"}]},
        {},
        "a reference names nothing ('#/$defs/nope')",
    ),
    "an-anchor-naming-nothing": (
        {"properties": {"p": {"$ref": "#x"}}},
        {},
        "a reference names nothing ('#x')",
    ),
    "an-anchor-naming-nothing-under-an-identifier": (
        {"$id": "http://a.invalid/r", "properties": {"p": {"$ref": "#x"}}},
        {},
        "a reference names nothing ('#x')",
    ),
    "a-pointer-naming-nothing-in-an-embedded-document": (
        {
            "$id": "http://a.invalid/r",
            "$defs": {"b": {"$id": "b"}},
            "properties": {"p": {"$ref": "b#/nope"}},
        },
        {},
        "a reference names nothing ('b#/nope')",
    ),
    "a-document-not-held": (
        {"$id": "http://other.invalid/root", "properties": {"p": {"$ref": "z"}}},
        {"p": 1},
        "a reference names a document not held ('http://other.invalid/z')",
    ),
    "a-document-not-held-without-a-base": (
        {"properties": {"p": {"$ref": "z"}}},
        {"p": 1},
        "a reference names a document not held ('z')",
    ),
    # A pointer into a document not held a dynamic reference names, by the URI
    # it names.
    "a-dynamic-reference-to-a-pointer-in-a-document-not-held": (
        {"properties": {"n": {"$dynamicRef": "https://x.invalid/a#/x"}}},
        {},
        "a reference names nothing ('https://x.invalid/a#/x')",
    ),
    "a-recursive-reference-to-a-pointer-in-a-document-not-held": (
        {
            "$schema": "https://json-schema.org/draft/2019-09/schema",
            "properties": {"n": {"$recursiveRef": "https://x.invalid/a#/x"}},
        },
        {},
        "a reference names nothing ('https://x.invalid/a#/x')",
    ),
    "draft-3-reached-by-a-relative-reference": (
        {"$id": "http://json-schema.org/draft-03/x", "$defs": {"u": {"$ref": "schema#/type"}}},
        {},
        "JSON Schema Draft 3 is not read ('http://json-schema.org/draft-03/schema')",
    ),
    "a-reference-to-a-value-that-is-no-schema": (
        {"x-data": [1], "properties": {"p": {"$ref": "#/x-data"}}},
        {},
        "a reference names no schema ('#/x-data')",
    ),
    "a-relative-reference-under-a-urn": (
        {"$id": "urn:example:root", "$defs": {"u": {"$ref": "other"}}},
        {},
        "a URI reference cannot be resolved against its base ('other')",
    ),
    "a-relative-identifier-under-a-urn": (
        {"$id": "urn:example:root", "$defs": {"a": {"$id": "x"}}},
        {},
        "a URI reference cannot be resolved against its base ('x')",
    ),
    "an-identifier-that-is-no-uri-reference": (
        {"$defs": {"a": {"$id": "http://[x/"}}},
        {},
        "a reference is no URI reference ('http://[x/')",
    ),
    "a-root-identifier-that-is-no-uri-reference": (
        {"$id": "http://[x/", "properties": {"p": {"type": "string"}}},
        {},
        "a reference is no URI reference ('http://[x/')",
    ),
    "a-reference-to-an-array-of-schemas": (
        {"allOf": [{"anyOf": [{}]}], "properties": {"p": {"$ref": "#/allOf"}}},
        {},
        "a reference names no schema ('#/allOf')",
    ),
    "of-two-references-to-equal-values-the-one-applied": (
        {
            "properties": {"p": {"$ref": "#/x-b"}},
            "$defs": {"c": {"$ref": "#/x-a"}},
            "x-a": 5,
            "x-b": 5,
        },
        {},
        "a reference names no schema ('#/x-b')",
    ),
    "of-two-references-naming-nothing-alike-the-one-applied": (
        {
            "$id": "http://a.invalid/r",
            "properties": {"p": {"$ref": "#k"}},
            "$defs": {"b": {"$id": "b"}, "u": {"$ref": "b#k"}},
        },
        {},
        "a reference names nothing ('#k')",
    ),
    "a-recursive-reference-as-written-to-no-schema": (
        {
            "$schema": "https://json-schema.org/draft/2019-09/schema",
            "properties": {"p": {"$recursiveRef": "#/$defs/x"}},
            "$defs": {"x": {"$ref": "#/x-data"}},
            "x-data": 5,
        },
        {},
        "a reference names no schema ('#/x-data')",
    ),
    "an-empty-reference-to-a-root-reaching-no-schema": (
        {
            "$defs": {
                "r": {
                    "$id": "http://a.invalid/r",
                    "properties": {"q": {"$ref": "#/x-data"}},
                    "x-data": 5,
                    "$defs": {"e": {"$ref": ""}},
                }
            },
            "properties": {"p": {"$ref": "http://a.invalid/r#/$defs/e"}},
        },
        {},
        "a reference names no schema ('#/x-data')",
    ),
    "a-recursive-reference-as-written-to-one-naming-nothing": (
        {
            "$schema": "https://json-schema.org/draft/2019-09/schema",
            "$id": "http://a.invalid/r",
            "properties": {"p": {"$recursiveRef": "#/$defs/x"}},
            "$defs": {"b": {"$id": "b"}, "x": {"$ref": "b#/nope"}},
        },
        {},
        "a reference names nothing ('b#/nope')",
    ),
    "an-empty-reference-to-a-root-naming-nothing": (
        {
            "$defs": {
                "r": {
                    "$id": "http://a.invalid/r",
                    "properties": {"q": {"$ref": "b#/nope"}},
                    "$defs": {"b": {"$id": "b"}, "e": {"$ref": ""}},
                }
            },
            "properties": {"p": {"$ref": "http://a.invalid/r#/$defs/e"}},
        },
        {},
        "a reference names nothing ('b#/nope')",
    ),
    # A 2019-09 $recursiveRef other than # reaches its resource's root too,
    # which an engine applies in its place.
    **{
        f"a-recursive-reference-through-its-resource-s-root-{name}": (
            {
                "$schema": "https://json-schema.org/draft/2019-09/schema",
                "$defs": {
                    "r": {
                        **named,
                        "$id": "http://a.invalid/r",
                        "properties": {"q": {"$ref": reference}},
                        "x-data": 5,
                        "$defs": {
                            "b": {"$id": "b"},
                            "x": {"type": "object"},
                            "s": {"$recursiveRef": "#/$defs/x"},
                        },
                    }
                },
                "properties": {"p": {"$ref": "http://a.invalid/r#/$defs/s"}},
            },
            {},
            why,
        )
        for name, reference, named, why in (
            ("to-no-schema", "#/x-data", {}, "a reference names no schema ('#/x-data')"),
            ("to-one-naming-nothing", "b#/nope", {}, "a reference names nothing ('b#/nope')"),
            (
                "to-no-schema-read-in-2020-12",
                "#/x-data",
                {"$schema": "https://json-schema.org/draft/2020-12/schema"},
                "a reference names no schema ('#/x-data')",
            ),
        )
    },
    # A dynamic reference lands on a resource of its dynamic scope declaring
    # its anchor, which an engine applies (RMK-2601).
    **{
        f"a-{keyword}-landing-{name}": (_landing(reference, dynamic=dynamic), {}, why)
        for keyword, dynamic in (("recursive", False), ("dynamic", True))
        for name, reference, why in (
            ("to-no-schema", "#/x-data", "a reference names no schema ('#/x-data')"),
            (
                "to-one-naming-nothing",
                "#/$defs/nope",
                "a reference names nothing ('#/$defs/nope')",
            ),
        )
    },
    # Past a resource of the scope declaring no $recursiveAnchor (RMK-2606).
    "a-recursive-landing-past-a-resource-without-the-anchor-to-no-schema": (
        _landing("#/x-data", past=True),
        {},
        "a reference names no schema ('#/x-data')",
    ),
}


@pytest.mark.parametrize(("schema", "content", "why"), _UNREACHED.values(), ids=_UNREACHED)
def test_a_reference_reaching_no_schema_is_named_as_written(
    schema: dict[str, Any], content: dict[str, Any], why: str
) -> None:
    result = SimpleNamespace(structured_content=content)
    with pytest.raises(RuntimeError) as raised:
        check_structured_content("count", schema, result)
    assert str(raised.value) == f"Invalid schema for tool count: {why}"


# A reference reaching no schema only where the root's dialect applies
# nothing, an object below the root naming a dialect: read in the root's
# dialect, the schema is valid. roomkit-rs's outside_the_root_dialect().
_OUTSIDE_THE_ROOT_DIALECT = {
    "dependencies-in-2020-12": {
        "x-meta": {"$schema": "https://json-schema.org/draft/2020-12/schema"},
        "dependencies": {"a": {"$ref": "#/x-data"}},
        "x-data": 5,
    },
    "a-ref-sibling-in-draft-7": {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "definitions": {"d": {"$schema": "http://json-schema.org/draft-07/schema#"}},
        "properties": {"p": {"$ref": "#/definitions/d", "items": {"$ref": "#/x-data"}}},
        "x-data": 5,
    },
    "additional-items-in-2020-12": {
        "x-meta": {"$schema": "https://json-schema.org/draft/2020-12/schema"},
        "additionalItems": {"$ref": "#/x-data"},
        "x-data": 5,
    },
}


@pytest.mark.parametrize(
    "schema", _OUTSIDE_THE_ROOT_DIALECT.values(), ids=_OUTSIDE_THE_ROOT_DIALECT
)
def test_a_reference_the_root_dialect_does_not_apply_is_not_read(schema: dict[str, Any]) -> None:
    check_structured_content("count", schema, SimpleNamespace(structured_content={}))


def test_a_schema_breaking_its_meta_schema_is_refused_in_the_engine_s_words() -> None:
    # jsonschema's best match; roomkit-rs gives its own engine's (RMK-2554).
    reading = read_schema("count", {"type": 5})
    assert reading.invalid == "5 is not valid under any of the given schemas"


# Two faults a schema writes, each named by n1 or n2, and the schema writing
# them in a given order.
_TWO_FAULTS: dict[str, tuple[Callable[[dict[str, Any], dict[str, Any]], Any], Any, Any]] = {
    "pointers-under-properties": (
        lambda first, second: {"properties": {**first, **second}},
        {"a": {"$ref": "#/n1"}},
        {"b": {"$ref": "#/n2"}},
    ),
    "pointers-under-keywords": (
        lambda first, second: {**first, **second},
        {"not": {"$ref": "#/n1"}},
        {"propertyNames": {"$ref": "#/n2"}},
    ),
    "identifiers-outside-the-subschemas": (
        lambda first, second: {
            "x-lib": {"n1": {"$id": "http://y.invalid/n1"}, "n2": {"$id": "http://y.invalid/n2"}},
            **first,
            **second,
        },
        {"not": {"$ref": "#/x-lib/n1"}},
        {"propertyNames": {"$ref": "#/x-lib/n2"}},
    ),
    "references-that-are-no-uri-reference": (
        lambda first, second: {**first, **second},
        {"not": {"$ref": "n1 x"}},
        {"propertyNames": {"$ref": "n2 x"}},
    ),
    "anchors-declared-twice": (
        lambda first, second: {**first, **second},
        {"allOf": [{"$anchor": "n1"}, {"$anchor": "n1"}]},
        {"anyOf": [{"$anchor": "n2"}, {"$anchor": "n2"}]},
    ),
}


@pytest.mark.parametrize("swapped", [False, True], ids=["n1-first", "n2-first"])
@pytest.mark.parametrize(("written", "n1", "n2"), _TWO_FAULTS.values(), ids=_TWO_FAULTS)
def test_of_two_faults_a_reading_names_the_first_written(
    written: Callable[[dict[str, Any], dict[str, Any]], Any], n1: Any, n2: Any, swapped: bool
) -> None:
    # Whatever the interpreter's hash seed; which fault roomkit-rs names
    # among several is its own (RMK-2554).
    invalid = read_schema("count", written(n2, n1) if swapped else written(n1, n2)).invalid
    first, second = ("n2", "n1") if swapped else ("n1", "n2")
    assert invalid is not None
    assert first in invalid
    assert second not in invalid


def test_a_schema_nesting_past_python_s_stack_fails_as_an_invalid_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Python's limit, not the rule's: the call fails as an invalid schema,
    # never with a RecursionError of its own. How deep that is depends on
    # the interpreter's recursion limit, so the overflow is raised here.
    def overflow(*_args: Any, **_kwargs: Any) -> None:
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(jsonschema.Draft202012Validator, "check_schema", overflow)
    result = SimpleNamespace(structured_content={})
    with pytest.raises(RuntimeError, match="Invalid schema for tool deep: it nests too deep"):
        check_structured_content("deep", {"type": "object"}, result)


@pytest.mark.parametrize(
    ("malformed", "value", "failure"),
    [
        ({"not": []}, 1, "AttributeError"),
        ({"$ref": 5}, 1, "AttributeError"),
        ({"type": "unknown"}, 1, "UnknownType"),
        ({"multipleOf": 0}, 1, "ZeroDivisionError"),
        ({"multipleOf": "a"}, 1, "TypeError"),
    ],
    ids=["a-subschema", "a-reference", "a-type", "a-divisor", "a-divisor-no-number"],
)
def test_a_malformed_part_a_reference_reaches_fails_as_an_invalid_schema(
    malformed: dict[str, Any], value: Any, failure: str
) -> None:
    # Outside the subschemas the dialect writes, its meta-schema checks
    # nothing: the engine fails on it as it applies it.
    schema = {"properties": {"n": {"$ref": "#/x-n"}}, "x-n": malformed}
    with pytest.raises(RuntimeError) as raised:
        check_structured_content("part", schema, SimpleNamespace(structured_content={"n": value}))
    assert str(raised.value) == f"Invalid schema for tool part: {failure}"


@pytest.mark.parametrize(
    ("pattern", "shown"),
    [
        (5, "a pattern is no string (int)"),
        ("[", "a pattern is no ECMA-262 regular expression ('[')"),
    ],
    ids=["no-string", "an-unbalanced-bracket"],
)
def test_a_pattern_a_reference_reaches_is_read_with_the_schema(pattern: Any, shown: str) -> None:
    # Outside the subschemas the dialect writes, where no meta-schema checks
    # it, a reference reaching a pattern applies it: the schema is invalid
    # as it is read, whether a result reaches it or not, where the engine
    # failed on it as it checked a result that did (RMK-2327).
    schema = {"properties": {"n": {"$ref": "#/x-n"}}, "x-n": {"pattern": pattern}}
    with pytest.raises(RuntimeError) as raised:
        check_structured_content("part", schema, SimpleNamespace(structured_content={}))
    assert str(raised.value) == f"Invalid schema for tool part: {shown}"


@pytest.mark.parametrize(
    "pattern",
    [
        "|".join(["ab"] * 80_000),
        "(" * 5_000 + "(?<a>x)|" * 5_000 + ")" * 5_000,
        "\\p{L}" * 13_107,
        "(" * 33 + "x" + ")" * 33,
    ],
    ids=[
        "alternatives-overflowing-the-stack",
        "nested-named-groups-taking-a-minute",
        "properties-taking-78-mb",
        "groups-nested-past-the-limit",
    ],
)
def test_a_pattern_past_the_engine_s_limits_invalidates_the_schema(pattern: str) -> None:
    # The engine compiles by recursion and keeps a property escape as a few
    # KiB: the first ended the process, the second was refused after 72 s,
    # the third read as valid holding 78 MB (RMK-2327). The fourth regress
    # compiles, past the nesting roomkit-rs's engine compiles too.
    schema = {"properties": {"s": {"pattern": pattern}}}
    with pytest.raises(RuntimeError) as raised:
        check_structured_content("part", schema, SimpleNamespace(structured_content={}))
    past = f"a pattern is past what the engine compiles ({pattern[:256]!r})"
    assert str(raised.value) == f"Invalid schema for tool part: {past}"


def test_a_pattern_at_the_engine_s_limits_is_read() -> None:
    # 32 groups nested, 256 | between alternatives, 64 property escapes.
    pattern = "(" * 31 + "(?:" + "|".join(["\\p{L}"] * 64 + ["a"] * 193) + ")" + ")" * 31
    schema = {"properties": {"s": {"pattern": pattern}}}
    check_structured_content("part", schema, SimpleNamespace(structured_content={"s": "é"}))
    with pytest.raises(RuntimeError, match="does not match"):
        check_structured_content("part", schema, SimpleNamespace(structured_content={"s": "1"}))


def test_a_back_reference_of_a_pattern_property_names_its_own_group() -> None:
    # jsonschema searches the names of patternProperties joined with | into
    # one pattern: a back reference of one named the group of another,
    # which ECMA-262 matches empty, and "b" passed (RMK-2327).
    schema = {"patternProperties": {"(a)\\1": {}, "(b)\\1": {}}, "additionalProperties": False}
    result = SimpleNamespace(structured_content={"b": 1})
    with pytest.raises(RuntimeError, match="'b' does not match any of the regexes"):
        check_structured_content("part", schema, result)


@pytest.mark.parametrize(
    ("names", "member"),
    [(["(a)\\1", "(b)\\1"], "aa"), ([f"^k{i}$" for i in range(300)], "k299")],
    ids=["a-back-reference", "more-names-than-a-pattern-s-alternatives"],
)
def test_a_member_a_pattern_property_names_is_no_additional_property(
    names: list[str], member: str
) -> None:
    # Each name searched apart: 300 names joined were past the engine's
    # limits on alternatives.
    schema = {"patternProperties": dict.fromkeys(names, {}), "additionalProperties": False}
    check_structured_content("part", schema, SimpleNamespace(structured_content={member: 1}))


def test_an_engine_failing_to_write_an_error_fails_as_an_invalid_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # jsonschema failing as it writes an error's text, which the reading did
    # not foresee: never its own exception. Failing as it checks a result:
    # test_a_subschema_referencing_cannot_crawl_is_checked_as_jsonschema_does.
    best_match = jsonschema.exceptions.best_match

    def unwritable(errors: Any) -> Any:
        error = best_match(errors)
        error.relative_schema_path = 5
        return error

    monkeypatch.setattr(jsonschema.exceptions, "best_match", unwritable)
    result = SimpleNamespace(structured_content={"n": "one"})
    with pytest.raises(RuntimeError) as raised:
        check_structured_content("engine", {"properties": {"n": {"type": "integer"}}}, result)
    assert str(raised.value) == "Invalid schema for tool engine: TypeError"


@pytest.mark.parametrize("failure", [KeyError, AttributeError, TypeError])
@pytest.mark.parametrize("place", ["checking", "writing"])
def test_a_failure_of_roomkit_s_own_check_is_raised_as_it_is(
    monkeypatch: pytest.MonkeyPatch, failure: type[Exception], place: str
) -> None:
    # roomkit's bug, not the server's schema: never an invalid schema.
    def failing(*_args: Any, **_kwargs: Any) -> None:
        raise failure("roomkit")

    if place == "checking":
        monkeypatch.setattr(_mcp_check_budget.Budget, "charge", failing)
    else:
        monkeypatch.setattr(_mcp_check_text, "_printed", failing)
    result = SimpleNamespace(structured_content={"n": "one"})
    with pytest.raises(failure, match="roomkit"):
        check_structured_content("roomkit", {"properties": {"n": {"type": "integer"}}}, result)


def test_an_unknown_dialect_is_read_once_with_a_warning_not_a_deprecation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A tool name of its own: a schema is read once per tool and schema.
    schema = {"$schema": "https://schemas.invalid/unknown-once", **_N}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # As a provider does: read once per listing, then each result checked.
        reading = read_schema("read_once", schema)
        for _ in range(2):
            result = SimpleNamespace(structured_content={"n": 1})
            check_structured_content("read_once", schema, result, reading)
    warned = [r for r in caplog.records if "names an unknown dialect" in r.getMessage()]
    assert [r.getMessage() for r in warned] == [
        "MCP tool 'read_once': its output schema names an unknown dialect "
        "('https://schemas.invalid/unknown-once'); read as 2020-12"
    ]


class _Pages:
    """A server whose listing pages as *cursors* says, one tool a page while
    *tools_until* allows, then empty pages: each page as it sends it."""

    def __init__(self, cursors: Callable[[int], str], tools_until: int) -> None:
        self.pages = 0
        self._cursors = cursors
        self._tools_until = tools_until

    async def __call__(self, params: Any) -> dict[str, Any]:
        self.pages += 1
        tool = {"name": f"t{self.pages}", "inputSchema": _OBJECT}
        tools = [tool] if self.pages <= self._tools_until else []
        return {"tools": tools, "nextCursor": self._cursors(self.pages)}


@pytest.mark.parametrize(
    ("cursors", "tools_until", "pages", "kept"),
    [
        pytest.param(lambda page: "again", 10**9, 2, 2, id="a repeated cursor"),
        pytest.param(lambda page: str(page * 2), 1, 2, 1, id="an empty page with a cursor"),
        pytest.param(lambda page: str(page), 10**9, _MAX_LIST_PAGES, _MAX_LIST_PAGES, id="no end"),
    ],
)
async def test_a_listing_that_pages_without_end_stops(
    caplog: pytest.LogCaptureFixture,
    cursors: Callable[[int], str],
    tools_until: int,
    pages: int,
    kept: int,
) -> None:
    read_page = _Pages(cursors, tools_until)
    tools = await _list_tools(read_page, "http://looping.invalid/mcp")
    assert read_page.pages == pages
    assert len(tools) == kept
    assert "http://looping.invalid/mcp pages tools/list without end" in caplog.text


@pytest.mark.parametrize(
    ("meta", "tags"),
    [
        ({"fastmcp": {"tags": ["send", "message"]}}, ["send", "message"]),
        ({"fastmcp": {"tags": [1, "send"]}}, ["send"]),
        ({"fastmcp": {"tags": "send"}}, []),
        ({"fastmcp": {"tags": None}}, []),
        ({"fastmcp": "send"}, []),
        ({"fastmcp": None}, []),
        ("not a mapping", []),
        (None, []),
    ],
)
def test_a_tag_a_server_wrote_badly_costs_it_no_tool(meta: Any, tags: list[str]) -> None:
    """A server's optional metadata: what is no list of texts is left out, and
    the tool stays, as roomkit-rs reads it (HITL e0bb4999)."""
    listed = SimpleNamespace(
        name="search", description="Search", input_schema={"type": "object"}, meta=meta
    )
    definition = _definition(listed, "server")
    assert definition is not None
    assert definition.tags == tags


def _tool(name: str, output_schema: dict[str, Any]) -> mt.Tool:
    return mt.Tool(name=name, description="", inputSchema=_OBJECT, outputSchema=output_schema)


def _count(required: str) -> mt.Tool:
    schema = {"type": "object", "properties": {required: {"type": "integer"}}}
    return _tool("count", {**schema, "required": [required]})


class _Answering:
    """A session that answers every call with the same structured content."""

    def __init__(self, structured: dict[str, Any]) -> None:
        self._structured = structured

    async def send_request(self, request: Any, result_type: Any) -> Any:
        # Built unvalidated: a result can nest past what pydantic walks.
        return mt.CallToolResult.model_construct(
            content=[], structured_content=self._structured, is_error=False
        )


def _listed(tools: list[mt.Tool], structured: dict[str, Any]) -> MCPToolProvider:
    """A connected provider that listed *tools*, each call answered with
    *structured*."""
    provider = MCPToolProvider("http://tools.invalid/mcp")
    provider._connected = True
    provider._session = _Answering(structured)
    provider._keep_listing(tools)
    return provider


async def test_a_name_listed_twice_keeps_its_first_output_schema() -> None:
    """The first definition of a name listed twice stands, its output schema
    with it: a result is checked against the schema the kept tool was listed
    with (RFC §21.2, RMK-1001)."""
    provider = _listed([_count("n"), _count("m")], {"n": 1})

    result = await provider.call_tool_result("count", {})

    assert result.structured_content == {"n": 1}


_HELD = 5.0
"""How long a step held by :func:`_held` waits for the event loop before it
says the loop was held."""


def _held(
    monkeypatch: pytest.MonkeyPatch, engine: Any, step: str
) -> tuple[asyncio.Event, threading.Event, list[None]]:
    """Hold *engine*'s *step* until released: it sets the first event, on the
    event loop, then waits for the second, which another coroutine sets. On
    the event loop, nothing else runs while it waits, so it fails. Each entry
    is counted in the list."""
    loop = asyncio.get_running_loop()
    running, released = asyncio.Event(), threading.Event()
    entries: list[None] = []
    original = getattr(engine, step)

    def held(*args: Any, **kwargs: Any) -> Any:
        entries.append(None)
        loop.call_soon_threadsafe(running.set)
        if not released.wait(_HELD):
            raise AssertionError(f"{step} held the event loop")
        return original(*args, **kwargs)

    monkeypatch.setattr(engine, step, held)
    return running, released, entries


_READING = (jsonschema.Draft202012Validator, "check_schema")
_CHECK = (jsonschema.exceptions, "best_match")


@pytest.mark.parametrize(("engine", "step"), [_READING, _CHECK], ids=["reading", "check"])
async def test_a_slow_output_schema_check_holds_no_other_conversation(
    monkeypatch: pytest.MonkeyPatch, engine: Any, step: str
) -> None:
    """A tool's output schema is read, then its result checked, off the event
    loop, which the call awaits: while one call's check runs, the kit's other
    conversations go on (RMK-2387). The step held here goes on only once
    another conversation has run."""
    running, released, _ = _held(monkeypatch, engine, step)

    async def another_conversation() -> None:
        await running.wait()
        released.set()

    provider = _listed([_count("n")], {"n": 1})
    other = asyncio.create_task(another_conversation())
    try:
        result = await provider.call_tool_result("count", {})
    finally:
        other.cancel()

    assert result.structured_content == {"n": 1}
    assert released.is_set()


async def test_a_call_cancelled_while_its_schema_is_read_ends_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call cancelled while its tool's output schema is read ends at once.
    The reading cannot be stopped: it runs to its end on its thread, and the
    next call checks against it, the schema read once (RMK-2387)."""
    running, released, entries = _held(monkeypatch, *_READING)
    provider = _listed([_count("n")], {"n": 1})

    call = asyncio.create_task(provider.call_tool_result("count", {}))
    await running.wait()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    released.set()
    result = await provider.call_tool_result("count", {})

    assert result.structured_content == {"n": 1}
    assert len(entries) == 1


async def test_calls_made_while_a_schema_is_read_share_that_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calls of a tool made while its output schema is still being read wait
    for that reading, rather than each starting its own: the schema is read
    once (RFC §21.2, RMK-2387)."""
    running, released, entries = _held(monkeypatch, *_READING)
    provider = _listed([_count("n")], {"n": 1})

    calls = [asyncio.create_task(provider.call_tool_result("count", {})) for _ in range(2)]
    # The reading's thread is entered after both calls reached the reading.
    await running.wait()
    released.set()
    results = await asyncio.gather(*calls)

    assert [result.structured_content for result in results] == [{"n": 1}, {"n": 1}]
    assert len(entries) == 1


async def test_a_reading_that_fails_without_a_verdict_is_read_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reading that fails on its own (here out of memory), giving no
    verdict on the schema, fails its call and is not kept: the next call
    reads the schema again. Only a verdict, the schema read or found
    invalid, is kept for the listing (RMK-2387)."""
    failures = [MemoryError()]
    check_schema = jsonschema.Draft202012Validator.check_schema

    def failing_once(*args: Any, **kwargs: Any) -> Any:
        if failures:
            raise failures.pop()
        return check_schema(*args, **kwargs)

    monkeypatch.setattr(jsonschema.Draft202012Validator, "check_schema", failing_once)
    provider = _listed([_count("n")], {"n": 1})

    with pytest.raises(MemoryError):
        await provider.call_tool_result("count", {})
    result = await provider.call_tool_result("count", {})

    assert result.structured_content == {"n": 1}


async def test_a_reading_cancelled_with_its_loop_s_tasks_is_read_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reading cancelled along with every task of its loop (a shutdown
    sweep, say) is not kept: the next call reads the schema again, rather
    than raising ``CancelledError`` until the next listing (RMK-2387)."""
    running, released, entries = _held(monkeypatch, *_READING)
    provider = _listed([_count("n")], {"n": 1})
    before = asyncio.all_tasks()

    call = asyncio.create_task(provider.call_tool_result("count", {}))
    await running.wait()
    for task in asyncio.all_tasks() - before:
        task.cancel()
    released.set()
    with pytest.raises(asyncio.CancelledError):
        await call
    result = await provider.call_tool_result("count", {})

    assert result.structured_content == {"n": 1}
    assert len(entries) == 2


@pytest.fixture
def small_thread_stacks() -> Iterator[None]:
    """New threads get 256 KiB of stack, as a process may set; restored after."""
    previous = threading.stack_size(256 * 1024)
    yield
    threading.stack_size(previous)


@pytest.fixture
def own_check_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    """A check thread of the test's own, started at its first check."""
    monkeypatch.setattr(_mcp_check_thread, "_worker", _mcp_check_thread._Worker())


@pytest.mark.usefixtures("own_check_thread")
async def test_a_check_thread_that_meets_an_exit_takes_the_next_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whatever the check thread meets between two jobs, it takes the next:
    a call completes, rather than waiting for a thread that ended
    (RMK-2387). Here a ``SystemExit`` reaches the thread after each job:
    the schema's reading, then the result's check."""
    run = _mcp_check_thread._run

    def run_then_exit(job: Any) -> None:
        run(job)
        raise SystemExit

    monkeypatch.setattr(_mcp_check_thread, "_run", run_then_exit)
    provider = _listed([_count("n")], {"n": 1})

    result = await asyncio.wait_for(provider.call_tool_result("count", {}), _HELD)

    assert result.structured_content == {"n": 1}


@pytest.mark.skipif(not hasattr(os, "fork"), reason="fork is POSIX's")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
@pytest.mark.usefixtures("own_check_thread")
async def test_a_forked_child_checks_on_a_thread_of_its_own() -> None:
    """A child forked while the parent's check thread is busy, a job queued
    behind it, checks on a thread and a queue of its own: it never waits
    for the parent's jobs (RMK-2387)."""
    loop = asyncio.get_running_loop()
    running, released = asyncio.Event(), threading.Event()

    def occupy() -> None:
        loop.call_soon_threadsafe(running.set)
        released.wait(_HELD)

    busy = asyncio.create_task(_mcp_check_thread.off_loop(occupy))
    await running.wait()
    queued = asyncio.create_task(_mcp_check_thread.off_loop(released.wait, _HELD))
    await asyncio.sleep(0)  # queued behind the busy one

    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            check = _listed([_count("n")], {"n": 1}).call_tool_result("count", {})
            asyncio.run(asyncio.wait_for(check, 1.0))
            code = 0
        finally:
            os._exit(code)
    _, status = await asyncio.to_thread(os.waitpid, pid, 0)
    released.set()
    await asyncio.gather(busy, queued)

    assert os.waitstatus_to_exitcode(status) == 0


@pytest.mark.usefixtures("small_thread_stacks", "own_check_thread")
async def test_a_result_nesting_past_python_s_stack_fails_as_an_invalid_schema() -> None:
    """A result nesting past Python's recursion limit fails as an invalid
    schema on the thread its check runs on, whatever stack the process gives
    new threads: never a crash (RMK-2387). On Python 3.12 and 3.13 this check
    takes about 700 KiB of stack before the limit, and a musl build gives a
    thread 128 KiB."""
    item: dict[str, Any] = {"$ref": "#/$defs/item"}
    nested = {"anyOf": [{"type": "integer"}, {"type": "array", "items": item}]}
    schema = {"$defs": {"item": nested}, "type": "object", "properties": {"v": item}}
    value: Any = 1
    for _ in range(sys.getrecursionlimit()):
        value = [value]
    provider = _listed([_tool("deep", schema)], {"v": value})

    with pytest.raises(RuntimeError, match="Invalid schema for tool deep: RecursionError"):
        await provider.call_tool_result("deep", {})


_LONG = " ".join(["lookup"] * 700)
_OBJECT = {"type": "object"}
_BIG_SCHEMA = {"type": "object", "properties": {"q": {"description": "x" * (32 * 1024)}}}


@pytest.mark.parametrize(
    ("name", "description", "schema", "kept"),
    [
        ("t" * 128, "Find.", _OBJECT, ("t" * 128, "Find.")),
        ("t" * 129, "Find.", _OBJECT, None),
        ("find", _LONG, _OBJECT, ("find", _LONG[:4094] + "…")),
        ("find", "Find.", _BIG_SCHEMA, None),
    ],
    ids=["longest-name", "name-too-long", "long-description", "schema-too-large"],
)
def test_a_listed_tool_is_bounded(
    name: str, description: str, schema: dict[str, Any], kept: tuple[str, str] | None
) -> None:
    """A tool is the server's declaration, handed to the model as written but
    bounded (RFC §21.2, RMK-1001): a name past 128 characters or a schema past
    32 KiB leaves the tool out, a description past 4,096 characters is cut at a
    word, as roomkit-rs bounds them."""
    listed = SimpleNamespace(name=name, description=description, input_schema=schema, meta=None)

    definition = _definition(listed, "server")

    if kept is None:
        assert definition is None
    else:
        assert definition is not None
        assert (definition.name, definition.description) == kept


_APP_ALONE = {"ui": {"visibility": ["app"]}}


@pytest.mark.parametrize(
    ("listed", "kept", "with_meta"),
    [
        ([(f"t{n}", "", None) for n in range(513)], [(f"t{n}", "") for n in range(512)], 0),
        ([("find", "First.", None), ("find", "Second.", None)], [("find", "First.")], 0),
        ([(f"a{n}", "", _APP_ALONE) for n in range(512)] + [("t", "", None)], [], 512),
        ([("board/move", "", _APP_ALONE)], [], 0),
    ],
    ids=[
        "512-tools",
        "a-name-listed-twice",
        "a-tool-of-the-app-alone-counts",
        "a-tool-of-the-app-alone-is-bounded-too",
    ],
)
def test_a_listing_keeps_512_tools_each_name_once(
    listed: list[tuple[str, str, Any]], kept: list[tuple[str, str]], with_meta: int
) -> None:
    """A listing keeps 512 tools at most, a tool its MCP App alone calls
    among them and bounded as any other (a name no vendor accepts is left
    out), and a name listed twice keeps its first definition (RFC §21.1,
    §21.2), as roomkit-rs reads a listing."""
    provider = MCPToolProvider("http://tools.invalid/mcp")

    provider._catalogue(
        [
            SimpleNamespace(name=name, description=text, input_schema=_OBJECT, meta=meta)
            for name, text, meta in listed
        ]
    )

    assert [(tool.name, tool.description) for tool in provider._tools] == kept
    assert len(provider._tool_meta) == with_meta


@pytest.mark.parametrize(
    ("first", "second", "served"),
    [(["model"], ["app"], False), (["app"], ["model"], True)],
    ids=["the-kept-definition-is-the-app-s", "the-kept-definition-is-the-model-s"],
)
async def test_a_name_listed_twice_is_served_as_its_kept_definition_says(
    monkeypatch: pytest.MonkeyPatch, first: list[str], second: list[str], served: bool
) -> None:
    """A name listed twice whose first definition is left out (a schema past
    32 KiB) keeps its second: no handler, forwarding or not, serves it when
    that one is its MCP App's alone, and the handler serves it when the model
    is offered it (RFC §21.2)."""
    provider = MCPToolProvider("http://tools.invalid/mcp")
    provider._keep_listing(
        [
            SimpleNamespace(
                name="move",
                description="",
                input_schema=_BIG_SCHEMA,
                output_schema=None,
                meta={"ui": {"visibility": first}},
            ),
            SimpleNamespace(
                name="move",
                description="",
                input_schema=_OBJECT,
                output_schema=None,
                meta={"ui": {"visibility": second}},
            ),
        ]
    )
    provider._connected = True
    ran = SimpleNamespace(
        is_error=False,
        content=[mt.TextContent(type="text", text="moved")],
        structured_content=None,
    )
    monkeypatch.setattr(provider, "call_tool_result", lambda *_, **__: _returning(ran))

    for gate_discovery in (True, False):
        handler = provider.as_tool_handler(gate_discovery=gate_discovery)
        if served:
            assert await handler("move", {}) == "moved"
        else:
            with pytest.raises(UnservedToolCallError):
                await handler("move", {})


async def _returning(value: Any) -> Any:
    return value
