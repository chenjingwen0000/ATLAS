
from __future__ import annotations

import logging
import os


def get_logger(name: str = "atlas") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(name)s] %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(os.environ.get("ATLAS_LOG_LEVEL", "INFO"))
        logger.propagate = False
    return logger
