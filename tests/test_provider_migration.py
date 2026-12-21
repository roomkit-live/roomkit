"""The deprecated names are a migration path, not a requirement for native users."""

from __future__ import annotations

import importlib
import importlib.util
import warnings
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("package", "old", "module", "new"),
    [
        ("roomkit", "OpenAIClassifier", "classifiers.openai", "OpenAIClassifier"),
        ("roomkit.providers.openai", "OpenAIAIProvider", "llm.openai", "OpenAI"),
        (
            "roomkit.providers.twilio",
            "TwilioWhatsAppProvider",
            "whatsapp.twilio",
            "TwilioWhatsApp",
        ),
        ("roomkit.providers.http", "parse_http_webhook", "http.webhook", "parse_http_webhook"),
        ("roomkit.video", "GeminiVisionProvider", "vision.gemini", "GeminiVision"),
    ],
)
def test_migrated_export_names_the_replacement(
    package: str, old: str, module: str, new: str
) -> None:
    source = importlib.import_module(package)
    with pytest.warns(FutureWarning) as caught:
        exported = getattr(source, old)
    assert len(caught) == 1
    assert f"from roomkit_providers.{module} import {new}" in str(caught[0].message)
    assert "will be removed" in str(caught[0].message)
    assert Path(caught[0].filename) == Path(__file__)
    assert callable(exported)


def test_from_import_warns_once_and_keeps_its_type() -> None:
    with pytest.warns(FutureWarning) as caught:
        from roomkit.providers.openai import OpenAIConfig
    from roomkit.providers.openai.config import OpenAIConfig as Definition

    assert len(caught) == 1
    assert OpenAIConfig is Definition


def test_shared_interfaces_and_mocks_are_not_deprecated() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from roomkit.classifiers import Classifier, MockClassifier
        from roomkit.providers.whatsapp import MockWhatsAppProvider, WhatsAppProvider

    assert issubclass(MockClassifier, Classifier)
    assert issubclass(MockWhatsAppProvider, WhatsAppProvider)


@pytest.mark.skipif(importlib.util.find_spec("roomkit_providers") is None, reason="optional wheel")
def test_native_entry_points_do_not_issue_migration_warnings() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from roomkit_providers.llm.openai import OpenAI, OpenAIConfig
        from roomkit_providers.whatsapp.twilio import TwilioConfig, TwilioWhatsApp

    assert all(callable(t) for t in (OpenAI, OpenAIConfig, TwilioConfig, TwilioWhatsApp))


@pytest.mark.parametrize("operation", ["classifier", "webhook"])
def test_outdated_binding_names_the_upgrade(
    monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    providers = pytest.importorskip("roomkit_providers")
    from roomkit.classifiers import OpenAIClassifier
    from roomkit.providers.http import HTTPProviderConfig, WebhookHTTPProvider

    monkeypatch.setattr(providers, "__version__", "0.5.0")
    with pytest.raises(ImportError, match=r"roomkit-providers>=0\.6\.0.*0\.5\.0"):
        if operation == "classifier":
            OpenAIClassifier(client=object())
        else:
            WebhookHTTPProvider(HTTPProviderConfig(webhook_url="https://93.184.216.34/hook"))


def test_vllm_factory_keeps_resolvable_type_hints() -> None:
    from typing import get_type_hints

    with pytest.warns(FutureWarning):
        from roomkit.providers.vllm import VLLMConfig, create_vllm_provider

    assert get_type_hints(create_vllm_provider)["config"] is VLLMConfig
