"""Shared SDK entry point for the optional decision clients."""

from __future__ import annotations

import os
from collections.abc import Mapping
from importlib import import_module
from typing import Any

from roomkit._provider_migration import require_provider_adapters
from roomkit.classifiers.base import Answers, Classifier, Question, State
from roomkit.providers._native_media import check_destination
from roomkit.providers._url_refusal import validate_environment_proxies


def native_classifier(
    vendor: str,
    name: str,
    *,
    api_key: str | None,
    model: str | None,
    timeout: float,
    **options: Any,
) -> Classifier:
    if options.get("client") is None:
        check_destination(vendor, None)
        validate_environment_proxies()
        if vendor == "openai" and api_key is None:
            api_key = os.getenv("OPENAI_API_KEY")
    path = f"roomkit_providers.classifiers.{vendor}"
    try:
        constructor = getattr(import_module(path), name)
    except ModuleNotFoundError as exc:
        if exc.name not in {"roomkit_providers", "roomkit_providers.classifiers", path}:
            raise
        extra = "typesafe" if vendor in {"jev", "system_one"} else vendor
        raise ImportError(
            f"{name} requires roomkit-providers. Install it with pip install roomkit[{extra}]"
        ) from exc
    if options.get("client") is not None:
        require_provider_adapters()
    return constructor(api_key=api_key, model=model, timeout=timeout, **options)


class DelegatingClassifier(Classifier):
    """Keep the SDK interface while the provider owns both client paths."""

    _client: Classifier

    async def classify(self, state: State, questions: Mapping[str, Question]) -> Answers:
        return await self._client.classify(state, questions)

    async def close(self) -> None:
        await self._client.close()
