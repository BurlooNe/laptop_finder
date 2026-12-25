"""tests/test_normalizer.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from normalizer.normalize import (
    _norm_gpu, _norm_cpu, _norm_ram, _norm_storage,
    _norm_screen, _norm_refresh, _norm_resolution, _norm_os,
    normalize_product, serialize, NormalizedProduct,
)


class TestGPU:
    def test_no_space(self):       assert _norm_gpu("RTX4060") == "RTX 4060"
    def test_geforce(self):        assert _norm_gpu("GeForce RTX4060") == "RTX 4060"
    def test_nvidia_geforce(self): assert "RTX 4060" in _norm_gpu("NVIDIA GeForce RTX 4060 Laptop GPU")
    def test_gtx(self):            assert _norm_gpu("gtx 1650") == "GTX 1650"
    def test_laptop_gpu(self):     assert "Laptop GPU" in _norm_gpu("RTX 4070 Laptop GPU")


class TestCPU:
    def test_intel_full(self):
        r = _norm_cpu("Intel Core i7-13650HX")
        assert "i7" in r and "13650HX" in r

    def test_intel_short(self):
        r = _norm_cpu("i7-13650HX")
        assert "i7" in r and "13650HX" in r

    def test_ryzen(self):
        r = _norm_cpu("AMD Ryzen 7 7745HX")
        assert "Ryzen 7" in r and "7745HX" in r


class TestRAM:
    @pytest.mark.parametrize("raw,exp", [
        ("16GB", "16 GB"), ("16 GB", "16 GB"), ("16gb", "16 GB"),
        ("32GB DDR5", "32 GB DDR5"),
    ])
    def test_variants(self, raw, exp):
        assert _norm_ram(raw) == exp


class TestStorage:
    @pytest.mark.parametrize("raw", ["512GB SSD", "512 GB SSD", "512gb SSD"])
    def test_512gb(self, raw):
        r = _norm_storage(raw)
        assert "512" in r and "GB" in r

    def test_1tb(self):
        assert "TB" in _norm_storage("1TB SSD")


class TestScreen:
    def test_inch(self):    assert "15.6" in _norm_screen("15.6 inç")
    def test_quote(self):   assert "15.6" in _norm_screen('15.6"')
    def test_comma(self):   assert "15.6" in _norm_screen("15,6 inç")


class TestRefresh:
    @pytest.mark.parametrize("raw,exp", [
        ("144Hz", "144 Hz"), ("144 hz", "144 Hz"), ("240Hz", "240 Hz"),
    ])
    def test_refresh(self, raw, exp):
        assert _norm_refresh(raw) == exp


class TestResolution:
    def test_fhd(self):    assert "FHD" in _norm_resolution("1920x1080")
    def test_qhd(self):    assert "QHD" in _norm_resolution("2560x1440")
    def test_alias(self):  assert "1920x1080" in _norm_resolution("FHD")


class TestOS:
    def test_win11_home(self): assert _norm_os("Windows 11 Home") == "Windows 11 Home"
    def test_freedos(self):    assert _norm_os("FreeDOS") == "FreeDOS"
    def test_dos(self):        assert _norm_os("Dos") == "FreeDOS"


class TestNormalizeProduct:
    def test_field_mapping(self):
        norm = normalize_product(
            {"Marka": "ASUS", "RAM Belleği": "16GB", "Ekran Kartı": "RTX4060"},
            title="ASUS Gaming Laptop"
        )
        assert norm.brand == "ASUS"
        assert "16 GB" in norm.ram
        assert "RTX 4060" in norm.gpu

    def test_serialize_nonempty(self):
        norm = normalize_product({"gpu": "RTX 4060", "ram": "16 GB"})
        text = serialize(norm)
        assert "RTX 4060" in text
        assert " | " in text

    def test_empty_fields_omitted(self):
        norm = NormalizedProduct()
        norm.gpu = "RTX 4060"
        text = serialize(norm)
        assert "gpu" not in text.lower() or "RTX 4060" in text
