"""config/logger.py — Merkezi Loguru logger."""
from __future__ import annotations
import sys
from loguru import logger as _logger
from config.settings import PATHS, LOG

_ready = False

def setup() -> None:
    global _ready
    if _ready:
        return
    PATHS["logs_dir"].mkdir(parents=True, exist_ok=True)
    _logger.remove()
    _logger.add(sys.stderr, level=LOG["level"],
                format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | "
                       "<cyan>{name}</cyan> — <level>{message}</level>",
                colorize=True)
    _logger.add(PATHS["logs_dir"] / "app.log",
                level=LOG["level"], rotation=LOG["rotation"],
                retention=LOG["retention"], encoding="utf-8")
    _ready = True

def get_logger(name: str):
    setup()
    return _logger.bind(name=name)
