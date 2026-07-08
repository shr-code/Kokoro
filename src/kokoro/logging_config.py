"""Logging setup for the ``kokoro`` logger namespace.

Structured-ish, human-readable lines: ``timestamp level logger message`` where callers embed
``key=value`` extras in the message. Never log memory content or secrets — only ids, tiers,
destinations, counts.
"""

from __future__ import annotations

import logging

_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"
_configured = False


def configure_logging(level: str) -> None:
    """Configure the ``kokoro`` logger. Idempotent: the handler is attached once, the level
    is (re)applied on every call so config changes take effect."""
    global _configured
    logger = logging.getLogger("kokoro")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not _configured:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(handler)
        logger.propagate = False
        _configured = True
