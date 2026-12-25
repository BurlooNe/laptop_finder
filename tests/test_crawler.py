"""tests/test_crawler.py — Playwright çağrısı yapmaz."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from crawler.hepsiburada import Product, _parse_price


class TestParsePrice:
    def test_tr_format(self):
        assert _parse_price("15.999,99 TL") == pytest.approx(15999.99, abs=1)

    def test_simple(self):
        assert _parse_price("15999") == 15999.0

    def test_no_digits(self):
        assert _parse_price("Stokta yok") is None


class TestProduct:
    def test_to_dict(self):
        p = Product(url="https://x.com/p-1", title="Test Laptop",
                    price="10.000 TL", price_float=10000.0,
                    features={"RAM": "16GB"}, sku="HBC123")
        d = p.to_dict()
        assert d["title"] == "Test Laptop"
        assert d["sku"] == "HBC123"

    def test_defaults(self):
        p = Product(url="https://x.com", title="X")
        assert p.price == ""
        assert p.images == []
        assert p.category == "gaming-laptop"


import pytest  # noqa (must be after test classes for _parse_price test)
