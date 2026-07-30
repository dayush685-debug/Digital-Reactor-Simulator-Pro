"""Centralized logging configuration for Digital-Reactor-Simulator-Pro.

Provides a single :func:`get_logger` factory so every module logs through a
consistently configured, non-duplicated handler chain. Logs are written both
to the console and to a rotating file under ``logs/`` so a simulation run
can be audited after the fact -- a common requirement in industrial digital
twin tooling.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Final

_LOG_DIRECTORY: Final[Path] = Path(__file__).resolve().parent / "logs"
_LOG_FILE: Final[Path] = _LOG_DIRECTORY / "reactor_simulator.log"
_LOG_FORMAT: Final[str] = (
    "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
)
_MAX_BYTES: Final[int] = 2_000_000
_BACKUP_COUNT: Final[int] = 3

_configured_loggers: set[str] = set()


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a configured :class:`~logging.Logger` for the given module.

    Repeated calls with the same ``name`` return a logger that already has
    its handlers attached, avoiding the common bug of duplicated log lines
    from re-adding handlers on every import in interactive environments
    like Streamlit's rerun model.

    Args:
        name: Usually ``__name__`` of the calling module.
        level: Minimum severity this logger will emit. Defaults to
            ``logging.INFO``.

    Returns:
        A logger writing to both stdout and a rotating log file at
        ``logs/reactor_simulator.log``.

    Example:
        >>> log = get_logger(__name__)
        >>> log.info("Simulation started")
    """
    logger = logging.getLogger(name)

    if name in _configured_loggers:
        return logger

    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(_LOG_FORMAT)

    console_handler = logging.StreamHandler(stream=sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)
    logger.addHandler(console_handler)

    try:
        _LOG_DIRECTORY.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            filename=_LOG_FILE,
            maxBytes=_MAX_BYTES,
            backupCount=_BACKUP_COUNT,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        file_handler.setLevel(level)
        logger.addHandler(file_handler)
    except OSError:
        logger.warning(
            "Could not create log file at %s; continuing with console "
            "logging only.",
            _LOG_FILE,
        )

    _configured_loggers.add(name)
    return logger
