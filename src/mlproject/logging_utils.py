"""Logging helpers.

A single :func:`get_logger` gives every module a consistent, named logger
that writes to stderr with a readable timestamp. Handlers are attached once so
importing the package twice does not duplicate log lines.
"""

from __future__ import annotations

import logging
import sys

_FORMAT = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
_DATEFMT = "%H:%M:%S"


def get_logger(name: str = "mlproject", level: int | str = logging.INFO) -> logging.Logger:
    """Return a configured logger.

    The logger gets a single stream handler the first time it is requested.
    Later calls only update the level, so logs never appear twice.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not any(getattr(h, "_mlproject", False) for h in logger.handlers):
        handler = logging.StreamHandler(stream=sys.stderr)
        handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
        handler._mlproject = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
        logger.propagate = False

    return logger
