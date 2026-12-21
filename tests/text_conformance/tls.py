"""Ephemeral TLS endpoint for clients whose service URL is fixed."""

from __future__ import annotations

import json
import ssl
import subprocess
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

_SERVICES = (
    "api.anthropic.com",
    "gateway.example.test",
    "gateway.test",
    "generativelanguage.googleapis.com",
    "europe-west1-aiplatform.googleapis.com",
    "api.yul-02.edge.polargrid.ai",
)


@cache
def certificate() -> tuple[ssl.SSLContext, TemporaryDirectory[str]]:
    """One test authority per worker. Its private keys never leave the temp directory."""
    temp = TemporaryDirectory()
    root = Path(temp.name)

    def openssl(*args: str) -> None:
        subprocess.run(["openssl", *args], cwd=root, check=True, capture_output=True)

    common = ("-newkey", "rsa:2048", "-nodes", "-out", "local.pem")
    openssl(
        "req",
        "-new",
        "-x509",
        *common,
        "-keyout",
        "ca.key",
        "-days",
        "1",
        "-subj",
        "/CN=RoomKit test CA",
        "-addext",
        "basicConstraints=critical,CA:TRUE",
    )
    openssl(
        "req",
        "-new",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-keyout",
        "host.key",
        "-subj",
        "/CN=localhost",
        "-out",
        "host.csr",
    )
    names = ",".join(f"DNS:{name}" for name in _SERVICES)
    (root / "hosts").write_text(f"subjectAltName={names}\n")
    openssl(
        "x509",
        "-req",
        "-in",
        "host.csr",
        "-CA",
        "local.pem",
        "-CAkey",
        "ca.key",
        "-CAcreateserial",
        "-out",
        "host.pem",
        "-days",
        "1",
        "-extfile",
        "hosts",
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(root / "host.pem", root / "host.key")
    return context, temp


def route(monkeypatch: pytest.MonkeyPatch, url: str) -> ssl.SSLContext:
    context, temp = certificate()
    root = Path(temp.name)
    monkeypatch.setenv("HTTPS_PROXY", url)
    monkeypatch.setenv("SSL_CERT_FILE", str(root / "local.pem"))
    # Never read local application credentials for the Vertex test.
    credentials = root / "application.json"
    credentials.write_text(
        json.dumps(
            {
                "type": "authorized_user",
                "client_id": "test",
                "client_secret": "test",
                "refresh_token": "test",
                "token_uri": url + "/test-token",
            }
        )
    )
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(credentials))
    return context
