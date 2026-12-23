"""SDK configuration and offline catalogue for Gemini on Vertex chat."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from roomkit.providers.ai.base import AIContext, AIMessage
from roomkit.providers.gemini import GeminiAIProvider
from roomkit.providers.gemini.config import GeminiConfig
from roomkit.providers.gemini.vertex import GeminiVertexConfig, GeminiVertexProvider
from tests.text_conformance.loopback import chat_server


def _vconfig(**overrides: Any) -> GeminiVertexConfig:
    defaults: dict[str, Any] = {
        "project": "my-proj",
        "location": "northamerica-northeast1",
    }
    defaults.update(overrides)
    return GeminiVertexConfig(**defaults)


class TestGeminiVertexConfig:
    def test_project_required(self) -> None:
        with pytest.raises(ValidationError):
            GeminiVertexConfig(location="us-central1")  # type: ignore[call-arg]

    def test_location_required(self) -> None:
        # Location is intentionally required (no default) to keep data in-region.
        with pytest.raises(ValidationError):
            GeminiVertexConfig(project="p")  # type: ignore[call-arg]

    def test_api_key_optional(self) -> None:
        # Vertex authenticates via ADC, not an API key.
        assert _vconfig().api_key is None


class TestGeminiVertexLabels:
    """Per-request billing labels, validated where they are configured.

    Cloud Billing groups a project's Vertex charges by request label, which is
    how one project's spend is attributed to the tenants it serves. Google
    refuses a malformed label on the request, so the same rules are applied
    when the config is built: a bad label fails when the deployment starts,
    not on a tenant's first message.
    """

    def test_valid_labels_are_kept_as_given(self) -> None:
        # An empty value, an accented letter and a caseless script (CJK) are
        # all allowed: "international characters allowed" in Google's words.
        labels = {"cost_center": "acme-42", "partner": "", "région": "qc", "租户": "acme"}

        assert _vconfig(labels=labels).labels == labels

    @pytest.mark.parametrize(
        ("labels", "match"),
        [
            ({"Tenant": "acme"}, "start with a lowercase letter"),
            ({"1tenant": "acme"}, "start with a lowercase letter"),
            ({"": "acme"}, "1 to 63 characters"),
            ({"t" * 64: "acme"}, "1 to 63 characters"),
            ({"tenant.id": "acme"}, "only lowercase letters, digits"),
            ({"tʼenant": "acme"}, "only lowercase letters, digits"),
            ({"tenant": "Acme"}, "may only contain lowercase letters"),
            ({"tenant": "acme corp"}, "may only contain lowercase letters"),
            ({"tenant": "acme²"}, "may only contain lowercase letters"),
            ({"tenant": "a" * 64}, "at most 63"),
            ({f"k{i}": "v" for i in range(65)}, "at most 64 labels"),
        ],
        ids=[
            "uppercase-key",
            "digit-first-key",
            "empty-key",
            "64-char-key",
            "dot-in-key",
            "modifier-letter-in-key",
            "uppercase-value",
            "space-in-value",
            "superscript-digit-in-value",
            "64-char-value",
            "65-labels",
        ],
    )
    def test_a_label_google_would_refuse_fails_at_configuration(
        self, labels: dict[str, str], match: str
    ) -> None:
        with pytest.raises(ValidationError, match=match):
            _vconfig(labels=labels)

    def test_the_developer_api_config_does_not_carry_the_field(self) -> None:
        """The SDK refuses ``labels`` in Developer API mode, so the field must
        not exist where that provider could read it."""
        assert "labels" not in GeminiConfig.model_fields


@pytest.mark.parametrize("labels", [None, {"tenant": "acme"}])
async def test_vertex_routes_the_request_with_the_configured_identity_and_labels(
    labels: dict[str, str] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with chat_server(monkeypatch, "vertex") as server:
        config = _vconfig(location="europe-west1", model="gemini-2.5-flash", labels=labels)
        provider = GeminiVertexProvider(config)
        server.clients.append(provider)
        assert isinstance(provider, GeminiAIProvider)
        data = (
            'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},'
            '"finishReason":"STOP"}]}\n\n'
        )
        server.answer = lambda _: httpx.Response(
            200, content=data, headers={"content-type": "text/event-stream"}
        )
        answer = await provider.generate(
            AIContext(messages=[AIMessage(role="user", content="hi")])
        )
        assert answer.content == "ok"
        [request] = server.requests
        assert request.headers["authorization"] == "Bearer local"
        assert "x-goog-api-key" not in request.headers
        assert "/projects/my-proj/locations/europe-west1/" in request.url.path
        payload = json.loads(request.content)
        assert payload.get("labels") == labels
        assert ("labels" in payload) == bool(labels)
