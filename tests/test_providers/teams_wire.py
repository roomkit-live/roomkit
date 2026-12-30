"""Exercise the native Teams client against an isolated local connector."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from threading import Thread
from typing import Any

import pytest

Reply = tuple[int, dict[str, Any]]


@contextmanager
def teams_wire(
    monkeypatch: pytest.MonkeyPatch, answer: Callable[[str, str, str], Reply]
) -> Iterator[None]:
    """Route all connector, login and signing-key requests to this test's server."""
    module = import_module("roomkit_providers.teams.botframework")
    native = import_module("roomkit_providers._native")
    original = module.BotFrameworkTeams.__init__

    class Connector(BaseHTTPRequestHandler):
        def respond(self) -> None:
            data = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            status, result = answer(self.command, self.path, data.decode())
            body = json.dumps(result).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = do_PUT = do_DELETE = respond  # noqa: N815 - HTTP handler dispatch names

        def log_message(self, format: str, *args: Any) -> None:
            pass

    def client(provider: Any, *args: Any, **kwargs: Any) -> None:
        original(provider, *args, **kwargs)
        config = provider._config
        secrets = {k: getattr(config, k) for k in ("app_password", "certificate_private_key")}
        provider._native = native._teams_replaying(
            "botframework",
            config.model_dump_json(),
            secrets,
            "127.0.0.1",
            server.server_port,
            time.time(),
        )

    with ThreadingHTTPServer(("127.0.0.1", 0), Connector) as server:
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        monkeypatch.setattr(module.BotFrameworkTeams, "__init__", client)
        try:
            yield
        finally:
            server.shutdown()
            thread.join()
