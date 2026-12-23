"""Compatibility entry point for the SystemOne classifier."""

from __future__ import annotations

from typing import Any

from roomkit.classifiers._native import DelegatingClassifier, native_classifier


class SystemOneClassifier(DelegatingClassifier):
    """Answers on a decision model behind any System One API.

    Example::

        from roomkit import SystemOneClassifier

        local = SystemOneClassifier("http://localhost:11434", model="d3:2b")  # Ollama
        proxy = SystemOneClassifier("http://litellm:4000", model="jev", api_key="sk-...")

    Args:
        base_url: The server's root URL; the call goes to
            ``{base_url}/v1/systemone``.
        model: The decision model, as the server names it, sent with every
            call. Required unless a ``client`` is given, whose own model is
            then sent: the SDK's default is a TypeSafe model.
        api_key: The server's key, when it asks for one; a local server
            asks for none. Never read from the environment.
        timeout: Seconds the whole call may take, retries included, before
            ``ClassifierError``. A local server may load its model on the
            first call.
        client: An ``AsyncTypeSafeClient`` to use instead of one made here
            (it is then the caller's to close); ``base_url`` and
            ``api_key`` are then its own.
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 10.0,
        client: Any | None = None,
    ) -> None:
        if client is None and not (base_url and model):
            raise ValueError(
                "SystemOneClassifier needs the server's base_url and a model, or a client"
            )
        self._client = native_classifier(
            "system_one",
            "SystemOneClassifier",
            api_key=api_key,
            model=model,
            timeout=timeout,
            client=client,
            base_url=base_url,
        )
