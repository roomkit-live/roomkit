"""Shared logging setup for RoomKit examples."""

from __future__ import annotations

import logging

from roomkit import content_logging_enabled

# The loggers whose DEBUG records carry what was heard and said.
_WORDS_LOGGERS = ("roomkit.voice", "roomkit.channels.realtime_voice")


def setup_logging(name: str, *, level: int = logging.INFO) -> logging.Logger:
    """Configure logging and return a named logger.

    Sets up ``basicConfig`` with a standard format, then returns
    ``logging.getLogger(name)``.  Safe to call multiple times — the
    ``basicConfig`` call is a no-op after the first invocation.

    RoomKit logs what a person said and what an agent answered at DEBUG
    only, through ``redact()``. ``ROOMKIT_LOG_CONTENT=1`` shows them: it
    sets the voice loggers to DEBUG, the per-second pipeline lines kept at
    *level*. Local runs only.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    if content_logging_enabled():
        for words in _WORDS_LOGGERS:
            logging.getLogger(words).setLevel(logging.DEBUG)
        logging.getLogger("roomkit.voice.pipeline").setLevel(level)
    return logging.getLogger(name)
