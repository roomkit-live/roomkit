"""Compatibility entry point for the Jev classifier."""

from __future__ import annotations

from typing import Any

from roomkit.classifiers._native import DelegatingClassifier, native_classifier


class JevClassifier(DelegatingClassifier):
    """Answers on Jev, with calibrated probabilities.

    Args:
        api_key: The TypeSafe key; the SDK reads ``TYPESAFE_API_KEY`` when None.
        model: A Jev model id, sent with every call, a ``client``'s too; the
            SDK's default when None.
        timeout: Seconds the whole call may take, retries included, before
            ``ClassifierError``.
        client: An ``AsyncTypeSafeClient`` to use instead of one made here (it
            is then the caller's to close).
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str | None = None,
        timeout: float = 3.0,
        client: Any | None = None,
    ) -> None:
        self._client = native_classifier(
            "jev", "JevClassifier", api_key=api_key, model=model, timeout=timeout, client=client
        )
