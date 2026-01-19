from __future__ import annotations

import logging
from pathlib import Path

from dotenv import load_dotenv

try:
    from pythonjsonlogger import jsonlogger
except ImportError:  # pragma: no cover - fallback when optional deps missing
    jsonlogger = None

try:
    from rich.logging import RichHandler
except ImportError:  # pragma: no cover - fallback when optional deps missing
    RichHandler = None

ROOT = Path(__file__).resolve().parents[2]

def load_env():
    load_dotenv(dotenv_path=ROOT / ".env")
    load_dotenv(dotenv_path=ROOT / ".env.local", override=True)


logger = logging.getLogger("ragops")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    if RichHandler is not None:
        handler = RichHandler(
            rich_tracebacks=True,
            show_time=False,
            show_level=False,
            show_path=False,
            markup=False,
        )
    else:
        handler = logging.StreamHandler()

    if jsonlogger is not None:
        formatter = jsonlogger.JsonFormatter(
            "%(asctime)s %(levelname)s %(name)s %(message)s %(module)s %(funcName)s %(lineno)d"
        )
    else:
        formatter = logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s %(message)s %(module)s %(funcName)s %(lineno)d"
        )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
