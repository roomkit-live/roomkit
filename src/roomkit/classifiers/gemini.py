"""Compatibility entry point for the Gemini classifier."""

from __future__ import annotations

from typing import Any

from roomkit.classifiers._native import DelegatingClassifier, native_classifier

DEFAULT_MODEL = "gemini-decision-1"


class GeminiClassifier(DelegatingClassifier):
    """Answers on Gemini's Decisions API, with calibrated probabilities.

    Example::

        from roomkit import GeminiClassifier, YesNoQuestion

        classifier = GeminiClassifier(api_key)
        answers = await classifier.classify(
            "Nova, can you book a table?",
            {"addressed": YesNoQuestion("Is the message addressed to Nova?")},
        )
        answers.yes("addressed")

    Args:
        api_key: The Gemini API key. Never read from the environment;
            required unless ``client`` is given.
        model: A model the Decisions API takes.
        timeout: Seconds the whole call may take before ``ClassifierError``.
        client: A ``google.genai.Client`` for the Gemini Developer API to use
            instead of one made here (it is then the caller's to close). Its
            calls name v1beta whatever version it was built for, and keep its
            retry settings; a Vertex AI client has no Decisions API.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = DEFAULT_MODEL,
        timeout: float = 3.0,
        client: Any | None = None,
    ) -> None:
        if client is None and not api_key:
            raise ValueError("GeminiClassifier needs an api_key, or a client")
        self._client = native_classifier(
            "gemini",
            "GeminiClassifier",
            api_key=api_key,
            model=model,
            timeout=timeout,
            client=client,
        )
