"""
crawler/__init__.py
===================
Playwright tabanlı Hepsiburada scraper.

Not: Bu katman OFFLINE_MODE ayarından etkilenmez —
     ürün verisi çekmek için her zaman internete çıkar.
"""

from crawler.hepsiburada import (
    Product, scrape_category, scrape_product, scrape_products_batch,
)

__all__ = [
    "Product", "scrape_category", "scrape_product", "scrape_products_batch",
]