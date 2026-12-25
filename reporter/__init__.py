"""
reporter/__init__.py
====================
Aktif rapor üreteci: component_report
(parça bazlı + hibrit + sıralanabilir HTML)
"""

from reporter.component_report import generate as component_report

__all__ = ["component_report"]