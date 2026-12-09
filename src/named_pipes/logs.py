"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Logging for the package.

Library code logs to ``logging.getLogger("named_pipes...")`` and prints
nothing. Warnings and errors reach stderr through Python's default handling;
:func:`enable_console_logging` is what the command-line entry points, and a
server created with ``verbose=True``, call to see the rest.
"""

import logging
import sys

LOGGER_NAME = "named_pipes"
_FORMAT = "[%(name)s] %(message)s"


class _StderrHandler(logging.StreamHandler):
    """Writes to whatever ``sys.stderr`` is when the record is emitted.

    A plain ``StreamHandler`` keeps the stream it was created with, which goes
    stale when stderr is replaced (a test runner's capture, a redirect).
    """

    def __init__(self):
        logging.Handler.__init__(self)

    @property
    def stream(self):
        return sys.stderr

    @stream.setter
    def stream(self, _value):
        pass


class _ShortName(logging.Filter):
    """Shows ``named_pipes.chat.server`` as ``chat``: the tag users know."""

    def filter(self, record: logging.LogRecord) -> bool:
        parts = record.name.split(".")
        if parts[0] == LOGGER_NAME and len(parts) > 1:
            record.name = parts[1]
        return True


def enable_console_logging(verbose: bool = False) -> None:
    """Send the package's log records to stderr.

    Warnings and errors always; with *verbose*, informational records too
    (model loading, the commands and events of a ``verbose`` server). Calling
    it again only ever lowers the level, so one verbose server is enough.
    """
    logger = logging.getLogger(LOGGER_NAME)
    level = logging.INFO if verbose else logging.WARNING
    handler = next((h for h in logger.handlers if isinstance(h, _StderrHandler)), None)
    if handler is None:
        handler = _StderrHandler()
        handler.setFormatter(logging.Formatter(_FORMAT))
        handler.addFilter(_ShortName())
        logger.addHandler(handler)
        logger.setLevel(level)
    elif level < logger.level or logger.level == logging.NOTSET:
        logger.setLevel(level)
