"""Tests for the llama.cpp provider: configuration, chat and server lifecycle."""

from __future__ import annotations

import os
import socket
import stat
import sys
import textwrap
from pathlib import Path

import pytest
from pydantic import ValidationError

from roomkit.providers.ai.base import AIContext, AIMessage, AITool, ProviderError
from roomkit.providers.ai.response_schema import ResponseSchemaError
from roomkit.providers.llamacpp import LlamaCppAIProvider, LlamaCppConfig

# ---------------------------------------------------------------------------
# A stand-in llama-server: /health, then one chat completion that calls a tool
# ---------------------------------------------------------------------------

_FAKE_SERVER = textwrap.dedent(
    """\
    #!{python}
    import json, os, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer

    args = sys.argv[1:]
    port = int(args[args.index("--port") + 1])
    from pathlib import Path
    root = Path(__file__).parent
    assert "ROOMKIT_UNRELATED_SECRET" not in os.environ
    (root / "pid").write_text(str(os.getpid()))
    with (root / "starts").open("a") as f:
        f.write(" ".join(args) + "\\n")
    if (root / "fail").exists():
        print("error: failed to load model 'nope'", file=sys.stderr, flush=True)
        sys.exit(3)
    if (root / "hang").exists():
        import time
        time.sleep(3600)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, body):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._json({{"status": "ok"}})

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if request.get("stream"):
                chunk = {{
                    "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
                    "choices": [{{"index": 0, "delta": {{"content": "ok"}},
                                 "finish_reason": "stop"}}],
                }}
                data = ("data: " + json.dumps(chunk) + "\\n\\ndata: [DONE]\\n\\n").encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            call = {{
                "id": "call_1", "type": "function",
                "function": {{"name": request["tools"][0]["function"]["name"],
                              "arguments": json.dumps({{"city": "Montréal"}})}},
            }}
            self._json({{
                "id": "c1", "object": "chat.completion", "created": 0, "model": "m",
                "choices": [{{"index": 0, "finish_reason": "tool_calls",
                             "message": {{"role": "assistant", "content": None,
                                         "tool_calls": [call]}}}}],
                "usage": {{"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
            }})

    print("server is listening", flush=True)
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
    """
)


@pytest.fixture
def fake_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    pytest.importorskip("roomkit_providers")
    monkeypatch.setenv("ROOMKIT_UNRELATED_SECRET", "test-value")
    path = tmp_path / "llama-server"
    path.write_text(_FAKE_SERVER.format(python=sys.executable))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


_WEATHER = AITool(
    name="get_weather",
    description="Current weather for a city",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}},
)


def _ask() -> AIContext:
    return AIContext(messages=[AIMessage(role="user", content="Weather?")], tools=[_WEATHER])


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class TestLlamaCppConfig:
    def test_model_is_the_only_required_field(self) -> None:
        config = LlamaCppConfig(model="org/repo-GGUF:Q4_K_M")
        assert config.max_tokens == 4096
        assert config.context_size == 8192
        assert config.gpu_layers is None
        assert config.binary is None

        with pytest.raises(ValidationError):
            LlamaCppConfig()  # type: ignore[call-arg]

    def test_blank_model_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="GGUF"):
            LlamaCppConfig(model="  ")

    def test_unknown_variant_is_refused(self) -> None:
        with pytest.raises(ValidationError, match=r"unknown llama\.cpp build variant"):
            LlamaCppConfig(model="m", variant="linux-x64-quantum")


# ---------------------------------------------------------------------------
# The provider owns the server
# ---------------------------------------------------------------------------


def _assert_stopped(server: Path) -> None:
    pid = int((server.parent / "pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


class TestLlamaCppAIProvider:
    async def test_first_request_starts_the_server_once_and_reads_the_tool_call(
        self, fake_server: Path, tmp_path: Path
    ) -> None:
        starts = tmp_path / "starts"
        config = LlamaCppConfig(model="org/repo-GGUF:Q4_K_M", binary=str(fake_server))
        ai = LlamaCppAIProvider(config)
        try:
            first = await ai.generate(_ask())
            await ai.generate(_ask())
        finally:
            await ai.close()

        assert [(c.name, c.arguments) for c in first.tool_calls] == [
            ("get_weather", {"city": "Montréal"})
        ]
        launches = starts.read_text().splitlines()
        assert len(launches) == 1
        assert "-hf org/repo-GGUF:Q4_K_M" in launches[0]
        assert "--jinja" in launches[0]
        assert "-ngl" not in launches[0]  # llama.cpp fits the GPU itself

    async def test_a_local_gguf_is_passed_as_a_file(
        self, fake_server: Path, tmp_path: Path
    ) -> None:
        starts = tmp_path / "starts"
        gguf = tmp_path / "model.gguf"
        gguf.write_bytes(b"")
        ai = LlamaCppAIProvider(
            LlamaCppConfig(model=str(gguf), binary=str(fake_server), gpu_layers=0)
        )
        try:
            await ai.start()
        finally:
            await ai.close()

        launch = starts.read_text()
        assert f"-m {gguf}" in launch
        assert "-ngl 0" in launch

    async def test_a_streamed_reply_starts_the_server_too(self, fake_server: Path) -> None:
        ai = LlamaCppAIProvider(LlamaCppConfig(model="m:Q4", binary=str(fake_server)))
        try:
            events = [e async for e in ai.generate_structured_stream(_ask())]
        finally:
            await ai.close()

        assert events
        _assert_stopped(fake_server)

    async def test_a_server_that_never_answers_times_out_and_is_stopped(
        self, fake_server: Path
    ) -> None:
        (fake_server.parent / "hang").touch()
        ai = LlamaCppAIProvider(
            LlamaCppConfig(model="m:Q4", binary=str(fake_server), startup_timeout=1.0)
        )
        with pytest.raises(ProviderError, match="startup_timeout"):
            await ai.start()

        _assert_stopped(fake_server)
        await ai.close()

    async def test_a_missing_gguf_file_says_so(self, fake_server: Path, tmp_path: Path) -> None:
        ai = LlamaCppAIProvider(
            LlamaCppConfig(model=str(tmp_path / "absent.gguf"), binary=str(fake_server))
        )
        with pytest.raises(ProviderError, match="model file does not exist"):
            await ai.start()
        await ai.close()

    async def test_a_configured_port_already_taken_is_refused(self, fake_server: Path) -> None:
        with socket.socket() as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen()
            port = busy.getsockname()[1]
            ai = LlamaCppAIProvider(
                LlamaCppConfig(model="m:Q4", binary=str(fake_server), port=port)
            )
            with pytest.raises(ProviderError, match="port .* is unavailable"):
                await ai.start()
            await ai.close()

    async def test_close_stops_the_server(self, fake_server: Path) -> None:
        ai = LlamaCppAIProvider(LlamaCppConfig(model="m:Q4", binary=str(fake_server)))
        await ai.start()
        await ai.start()
        assert len((fake_server.parent / "starts").read_text().splitlines()) == 1
        await ai.close()
        _assert_stopped(fake_server)

    async def test_a_server_that_dies_at_startup_says_why(self, fake_server: Path) -> None:
        (fake_server.parent / "fail").touch()
        ai = LlamaCppAIProvider(LlamaCppConfig(model="nope", binary=str(fake_server)))
        try:
            with pytest.raises(ProviderError) as info:
                await ai.start()
        finally:
            await ai.close()

        assert "exit status: 3" in str(info.value)
        assert "failed to load model 'nope'" not in str(info.value)

    def test_name_and_endpoint(self, fake_server: Path) -> None:
        ai = LlamaCppAIProvider(LlamaCppConfig(model="m", binary=str(fake_server), port=18089))
        assert ai.name == "llamacpp"
        assert ai.base_url == "http://127.0.0.1:18089/v1"
        assert ai.model_name == "m"


class TestLlamaCppResponseSchema:
    async def test_a_schema_it_cannot_carry_is_refused_before_the_server_starts(
        self, fake_server: Path, tmp_path: Path
    ) -> None:
        starts = tmp_path / "starts"
        ai = LlamaCppAIProvider(LlamaCppConfig(model="m:Q4", binary=str(fake_server)))
        schema = {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        }
        try:
            with pytest.raises(ResponseSchemaError) as exc:
                await ai.generate(_ask().model_copy(update={"response_schema": schema}))
        finally:
            await ai.close()

        assert exc.value.reason == "unsupported"  # the turn also carries tools
        assert not starts.exists()


@pytest.mark.parametrize("kind", ["llm", "classifiers"])
def test_llamacpp_needs_the_native_package_even_with_vendor_sdks(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    from roomkit.classifiers.llamacpp import LlamaCppClassifier

    monkeypatch.setitem(sys.modules, f"roomkit_providers.{kind}.llamacpp", None)
    config = LlamaCppConfig(model="org/repo:Q4")
    constructor = LlamaCppAIProvider if kind == "llm" else LlamaCppClassifier
    with pytest.raises(ImportError, match=r"roomkit\[llamacpp\]"):
        constructor(config)
