"""Tests for the central content-redaction policy."""

from __future__ import annotations

import logging

import pytest

from roomkit.telemetry.redaction import (
    content_logging_enabled,
    log_content,
    redact,
    set_content_logging,
)


@pytest.fixture(autouse=True)
def _reset_content_logging():
    """Content logging is a process-wide global — restore it after each test."""
    original = content_logging_enabled()
    yield
    set_content_logging(original)


def test_redacted_by_default() -> None:
    set_content_logging(False)
    assert content_logging_enabled() is False
    out = redact("secret transcript")
    assert "secret" not in out
    assert "17 chars" in out  # len("secret transcript") == 17


def test_full_content_when_enabled() -> None:
    set_content_logging(True)
    assert content_logging_enabled() is True
    assert redact("secret transcript") == "secret transcript"


def test_none_and_non_string() -> None:
    set_content_logging(False)
    assert redact(None) == "<none>"
    assert "5 chars" in redact(12345)  # str(12345) has length 5


def test_no_content_reaches_logs_by_default(caplog: pytest.LogCaptureFixture) -> None:
    set_content_logging(False)
    log = logging.getLogger("roomkit.voice")
    with caplog.at_level(logging.DEBUG, logger="roomkit.voice"):
        log.debug("Transcription: %s", redact("my SIN is 123-456-789"))
    assert "123-456-789" not in caplog.text
    assert "redacted" in caplog.text


@pytest.mark.parametrize("content_logging", [False, True])
def test_log_content_keeps_the_text_below_its_level(
    caplog: pytest.LogCaptureFixture, content_logging: bool
) -> None:
    """The record at the call's level carries the text's length alone; the
    text goes to DEBUG through redact(), so only with content logging on
    does it reach a record, and never one above DEBUG (RMK-2589). Both
    records name the caller."""
    set_content_logging(content_logging)
    log = logging.getLogger("roomkit.voice")
    with caplog.at_level(logging.DEBUG, logger="roomkit.voice"):
        log_content(log, logging.INFO, "Heard (session %s)", "s1", content="my SIN is 123")

    info, debug = caplog.records
    assert (info.levelno, info.getMessage()) == (logging.INFO, "Heard (session s1) (13 chars)")
    shown = "my SIN is 123" if content_logging else "<redacted:13 chars>"
    assert (debug.levelno, debug.getMessage()) == (logging.DEBUG, f"Heard (session s1): {shown}")
    assert {info.funcName, debug.funcName} == {"test_log_content_keeps_the_text_below_its_level"}


def test_log_content_of_no_content_writes_none(caplog: pytest.LogCaptureFixture) -> None:
    """No content is written ``<none>``, at both levels, as redact(None) is."""
    set_content_logging(False)
    log = logging.getLogger("roomkit.voice")
    with caplog.at_level(logging.DEBUG, logger="roomkit.voice"):
        log_content(log, logging.INFO, "Heard", content=None)

    assert [r.getMessage() for r in caplog.records] == ["Heard (<none>)", "Heard: <none>"]
