"""Compatibility entry point for the OpenAI classifier."""

from __future__ import annotations

from typing import Any

from roomkit.classifiers._native import DelegatingClassifier, native_classifier

DEFAULT_MODEL = "gpt-6-luna"


class OpenAIClassifier(DelegatingClassifier):
    """Answers on OpenAI's Decisions API, with probabilities.

    Args:
        api_key: The OpenAI key; the SDK reads ``OPENAI_API_KEY`` when None.
        model: A model the Decisions API takes.
        timeout: Seconds the whole call may take, retries included, before
            ``ClassifierError``.
        client: An ``AsyncOpenAI`` to use instead of one made here (it is then
            the caller's to close).
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = DEFAULT_MODEL,
        timeout: float = 3.0,
        client: Any | None = None,
    ) -> None:
        self._client = native_classifier(
            "openai",
            "OpenAIClassifier",
            api_key=api_key,
            model=model,
            timeout=timeout,
            client=client,
        )
