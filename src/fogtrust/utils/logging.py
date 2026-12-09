"""Structured logging setup for FoG-Trust without leaking raw sensor traces."""

from __future__ import annotations

import logging
import sys


def get_logger(name: str = "fogtrust", level: int = logging.INFO) -> logging.Logger:
    """Return a configured console logger for FoG-Trust modules."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
