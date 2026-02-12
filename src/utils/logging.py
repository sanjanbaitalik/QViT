"""Simple dual-output logger: console + optional file."""

import logging
import sys
from pathlib import Path
from typing import Optional


_configured = False


def setup_logger(
    name: str = "qvit",
    log_file: Optional[str] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Return (and configure once) a logger that writes to *stderr* and,
    optionally, to *log_file*.

    Repeated calls with the same *name* return the same logger.
    """
    global _configured
    logger = logging.getLogger(name)

    if _configured:
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler(sys.stderr)
    ch.setLevel(level)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File handler (optional)
    if log_file is not None:
        p = Path(log_file)
        p.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(str(p))
        fh.setLevel(level)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    _configured = True
    return logger
