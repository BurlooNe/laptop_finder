"""
config/ram_guard.py
====================
RAM kullanımını izler ve sınır aşımında uyarır.

Kullanım:
    from config.ram_guard import check, current_ram_mb
    check()                    # uyarı verir
    check(raise_on_exceed=True) # MemoryError fırlatır
"""

from __future__ import annotations

import psutil

from config.settings import RAM_LIMIT_BYTES
from config.logger import get_logger

logger = get_logger(__name__)

_warned = False      # tekrarlayan uyarıyı bastır


def current_ram_bytes() -> int:
    """Prosesin anlık RSS bellek kullanımı (byte)."""
    return psutil.Process().memory_info().rss


def current_ram_mb() -> float:
    return round(current_ram_bytes() / 1024 / 1024, 1)


def available_mb() -> float:
    """Sistemde kalan boş bellek (MB)."""
    return round(psutil.virtual_memory().available / 1024 / 1024, 1)


def check(raise_on_exceed: bool = False) -> bool:
    """
    RAM sınırını kontrol eder.

    Args:
        raise_on_exceed: True ise sınır aşıldığında MemoryError fırlatır.

    Returns:
        True → sınır içinde (veya sınır yok)
        False → sınır aşıldı
    """
    global _warned

    if RAM_LIMIT_BYTES is None:
        return True

    used = current_ram_bytes()
    limit_mb = RAM_LIMIT_BYTES / 1024 / 1024
    used_mb = used / 1024 / 1024

    if used > RAM_LIMIT_BYTES:
        msg = (f"RAM sınırı aşıldı: {used_mb:.0f} MB / {limit_mb:.0f} MB "
               f"(boş sistem belleği: {available_mb():.0f} MB)")
        if not _warned:
            logger.warning(msg)
            _warned = True
        if raise_on_exceed:
            raise MemoryError(msg)
        return False

    _warned = False
    logger.debug(f"RAM: {used_mb:.0f} / {limit_mb:.0f} MB")
    return True


def reset_warning() -> None:
    """Uyarı bayrağını sıfırlar (yeni işlem başlarken)."""
    global _warned
    _warned = False