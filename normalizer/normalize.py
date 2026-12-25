"""
normalizer/normalize.py
========================
Ham ürün özelliklerini standart alanlara ve değerlere dönüştürür.

  normalize_product(raw_features, title, ...) → NormalizedProduct
  serialize(normalized)                        → embedding metni

Başlıktan çıkarım stratejisi:
  Hepsiburada başlıkları "16GB 1TB RTX5060 8GB" gibi ardışık
  kapasiteler içerir; hangisi RAM, hangisi disk, hangisi VRAM
  belirsizdir. Tüm kapasiteler konumlarıyla toplanıp bağlama
  göre atanır (DDR yakınsa RAM, SSD yakınsa disk, GPU'dan hemen
  sonraysa VRAM).

Türkçe Unicode notu:
  Python'da "İ".lower() → "i̇" (i + U+0307), yani İKİ karakter.
  Ayrıca "I".lower() Türkçe'de "ı" olmalı ama İngilizce kısaltmalarda
  "i" olmalı ("HDMI" → "hdmi", "IŞIK" → "ışık").
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, asdict


# ─── Anahtar normalizasyonu (sözlükten ÖNCE tanımlanmalı) ─────────────────────

def _normalize_key(s: str) -> str:
    """
    Alan adını eşleştirme için normalleştirir.

        "İşlemci Tipi"  →  "işlemci tipi"
        "HDMI"          →  "hdmi"      (İngilizce kısaltma)
        "IŞIK"          →  "ışık"      (Türkçe kelime)
    """
    s = (s.replace("İ", "i")
          .replace("Ş", "ş").replace("Ğ", "ğ")
          .replace("Ü", "ü").replace("Ö", "ö").replace("Ç", "ç"))

    out: list[str] = []
    for word in s.split(" "):
        if "I" in word:
            has_tr = any(c in "şğüöçıŞĞÜÖÇ" for c in word)
            word = word.replace("I", "ı" if has_tr else "i")
        out.append(word)
    s = " ".join(out)

    s = s.lower()
    s = unicodedata.normalize("NFC", s).replace("\u0307", "")
    return s.strip()


# ─── Alan Adı Eşlemesi ────────────────────────────────────────────────────────

_FIELD_MAP: dict[str, str] = {
    # ── Marka / Model ──
    "marka": "brand",
    "brand": "brand",
    "üretici": "brand",
    "üretici bilgisi": "brand",
    "manufacturer": "brand",
    "üretici firma": "brand",
    "model": "model",
    "model adı": "model",
    "model no": "model",

    # ── İşlemci ──
    "işlemci tipi": "cpu",
    "işlemci markası ve modeli": "cpu",
    "cpu": "cpu",
    "processor": "cpu",
    "işlemci": "cpu_model",
    "işlemci modeli": "cpu_model",
    "işlemci nesli": "cpu_gen",
    "temel işlemci hızı": "cpu_speed",
    "işlemci hızı": "cpu_speed",
    "işlemci frekansı": "cpu_speed",
    "maksimum işlemci hızı": "cpu_speed_max",
    "işlemci cache": "cpu_cache",
    "önbellek": "cpu_cache",
    "l3 önbellek": "cpu_cache",
    "işlemci çekirdek sayısı": "cpu_cores",
    "çekirdek sayısı": "cpu_cores",
    "thread sayısı": "cpu_threads",

    # ── Ekran Kartı ──
    "ekran kartı": "gpu",
    "ekran kartı modeli": "gpu",
    "grafik kartı": "gpu",
    "grafik kartı modeli": "gpu",
    "gpu": "gpu",
    "vga": "gpu",
    "ekran kartı hafızası": "gpu_vram",
    "ekran kartı belleği": "gpu_vram",
    "grafik belleği": "gpu_vram",
    "vram": "gpu_vram",
    "ekran kartı bellek tipi": "gpu_vram_type",
    "ekran kartı işlemcisi": "gpu_chip",
    "ekran kartı tipi": "gpu_type",

    # ── Bellek ──
    "ram": "ram",
    "ram belleği": "ram",
    "ram miktarı": "ram",
    "bellek": "ram",
    "bellek kapasitesi": "ram",
    "sistem belleği": "ram",
    "memory": "ram",
    "ram tipi": "ram_type",
    "bellek tipi": "ram_type",
    "ram hızı": "ram_speed",
    "bellek hızı": "ram_speed",
    "maksimum ram": "ram_max",
    "bellek yuvası": "ram_slots",

    # ── Depolama ──
    "depolama": "storage",
    "depolama kapasitesi": "storage",
    "ssd": "storage",
    "ssd kapasitesi": "storage",
    "dahili depolama": "storage",
    "disk kapasitesi": "storage",
    "disk": "storage",
    "storage": "storage",
    "m.2 ssd": "storage",
    "nvme ssd": "storage",
    "depolama tipi": "storage_type",
    "emmc kapasitesi": "storage_emmc",
    "hdd": "hdd",
    "harddisk kapasitesi": "hdd",

    # ── Ekran ──
    "ekran boyutu": "screen_size",
    "ekran büyüklüğü": "screen_size",
    "ekran": "screen_size",
    "ekran inç": "screen_size",
    "panel boyutu": "screen_size",
    "ekran boyut aralığı": "screen_range",
    "ekran özelliği": "screen_feature",
    "ekran çözünürlüğü": "resolution",
    "max ekran çözünürlüğü": "resolution",
    "çözünürlük": "resolution",
    "resolution": "resolution",
    "ekran panel tipi": "panel_type",
    "panel tipi": "panel_type",
    "ekran teknolojisi": "panel_type",
    "panel": "panel_type",
    "ekran yenileme hızı": "refresh_rate",
    "yenileme hızı": "refresh_rate",
    "refresh rate": "refresh_rate",
    "parlaklık": "brightness",
    "dokunmatik ekran": "touchscreen",

    # ── Sistem ──
    "işletim sistemi": "os",
    "os": "os",
    "operating system": "os",
    "yapay zeka desteği": "ai_support",

    # ── Pil / Kasa ──
    "pil": "battery",
    "batarya": "battery",
    "pil kapasitesi": "battery",
    "batarya kapasitesi": "battery",
    "battery": "battery",
    "şarjlı kullanım süresi": "battery_life",
    "ağırlık": "weight",
    "cihaz ağırlığı": "weight",
    "ürün ağırlığı": "weight",
    "weight": "weight",
    "boyutlar": "dimensions",
    "ürün boyutları": "dimensions",
    "kalınlık": "thickness",
    "renk": "color",
    "ürün rengi": "color",
    "colour": "color",

    # ── Bağlantılar ──
    "usb": "ports_usb",
    "usb portu": "ports_usb",
    "usb bağlantı noktası": "ports_usb",
    "usb 3.2": "ports_usb32",
    "usb 3.1": "ports_usb31",
    "usb 3.0": "ports_usb30",
    "usb 2.0": "ports_usb20",
    "type-c": "ports_usbc",
    "usb-c": "ports_usbc",
    "thunderbolt": "ports_thunderbolt",
    "hdmi": "ports_hdmi",
    "displayport": "ports_dp",
    "ethernet": "ports_ethernet",
    "10/100 ethernet": "ports_ethernet",
    "rj-45": "ports_ethernet",
    "wifi": "wifi",
    "wi-fi": "wifi",
    "wi-fi standardı": "wifi",
    "kablosuz bağlantı": "wifi",
    "bluetooth": "bluetooth",
    "bluetooth özelliği": "bluetooth",
    "kart okuyucu": "card_reader",
    "optik sürücü": "optical_drive",

    # ── Giriş / Çevre ──
    "klavye": "keyboard",
    "aydınlatmalı klavye": "keyboard_backlight",
    "klavye aydınlatması": "keyboard_backlight",
    "rgb klavye": "keyboard_rgb",
    "numpad": "numpad",
    "webcam": "camera",
    "kamera": "camera",
    "kamera çözünürlüğü": "camera_res",
    "parmak izi okuyucu": "fingerprint",

    # ── Ticari ──
    "kullanım amacı": "usage",
    "garanti": "warranty",
    "garanti süresi": "warranty",
    "garanti süresi (ay)": "warranty",
    "garanti tipi": "warranty_type",
    "menşei": "origin",
    "paket içeriği": "package",
    "ürün kodu": "sku",
    "stok kodu": "sku",
}

_FIELD_MAP = {_normalize_key(k): v for k, v in _FIELD_MAP.items()}


# ─── Değer Normalizatörleri ───────────────────────────────────────────────────

def _norm_gpu(v: str) -> str:
    s = re.sub(r"(?i)(nvidia\s+)?(geforce\s+)?", "", v).strip()
    s = re.sub(r"(?i)(rtx|gtx)\s*(\d{3,4})",
               lambda m: m.group(1).upper() + " " + m.group(2), s)
    s = re.sub(r"(?i)(radeon\s+)?(rx)\s*(\d{3,4})",
               lambda m: "RX " + m.group(3), s)
    s = re.sub(r"(?i)\blaptop gpu\b", "Laptop GPU", s)
    s = re.sub(r"(?i)\bmax-q\b", "Max-Q", s)
    return re.sub(r"\s+", " ", s).strip()


def _norm_cpu(v: str) -> str:
    """
    CPU adını tam ve standart forma getirir.

        "i7 13650HX"          → "Intel Core i7-13650HX"
        "i9-14900HX"          → "Intel Core i9-14900HX"
        "Ryzen AI 7 350"      → "AMD Ryzen AI 7 350"
        "Core Ultra 9 275HX"  → "Intel Core Ultra 9 275HX"
        "Core 5 210H"         → "Intel Core 5 210H"
    """
    if not v:
        return ""

    # Intel Core Ultra — "Core Ultra 9 275HX"
    m = re.search(r"(?i)\bcore\s+ultra\s*(\d)\s*[-–]?\s*(\d{3}[A-Z]{0,3})?\b", v)
    if m:
        sfx = f" {m.group(2).upper()}" if m.group(2) else ""
        return f"Intel Core Ultra {m.group(1)}{sfx}"

    # AMD Ryzen AI — "Ryzen AI 7 350", "Ryzen AI 9 HX 370"
    m = re.search(r"(?i)\bryzen\s+ai\s+(\d)\s*(HX\s*)?[-–]?\s*(\d{3}[A-Z]{0,3})\b", v)
    if m:
        hx = "HX " if m.group(2) else ""
        return f"AMD Ryzen AI {m.group(1)} {hx}{m.group(3).upper()}"

    # Intel Core 5/7/9 (yeni seri, "i" öneki yok) — "Core 5 210H"
    m = re.search(r"(?i)\bcore\s+([579])\s+(\d{3}[A-Z]{1,3})\b", v)
    if m:
        return f"Intel Core {m.group(1)} {m.group(2).upper()}"

    # Intel Core i3/i5/i7/i9 — "i7-13650HX", "i7 13650HX"
    m = re.search(r"(?i)(?:intel\s+)?(?:core\s+)?\b(i[3579])\s*[-–]?\s*"
                  r"(\d{4,5}[A-Z]{0,3})\b", v)
    if m:
        return f"Intel Core {m.group(1).lower()}-{m.group(2).upper()}"

    # AMD Ryzen — "Ryzen 7 7735HS", "Ryzen 9 8945HX3D"
    m = re.search(r"(?i)(?:amd\s+)?\bryzen\s*([3579])\s*[-–]?\s*"
                  r"(\d{3,5}[A-Z0-9]{0,4})\b", v)
    if m:
        return f"AMD Ryzen {m.group(1)} {m.group(2).upper()}"

    return v.strip()


def _norm_ram(v: str) -> str:
    m = re.match(r"(?i)(\d+)\s*[gG][bB](.*)", v.strip())
    if m:
        suffix = re.sub(r"\s+", " ", m.group(2).strip().upper())
        return f"{m.group(1)} GB {suffix}".strip()
    return v.strip()


def _norm_storage(v: str) -> str:
    m = re.match(r"(?i)(\d+)\s*([gGtT][bB])(.*)", v.strip())
    if m:
        unit = m.group(2).upper()
        suffix = re.sub(r"\s+", " ", m.group(3).strip().upper()) or "SSD"
        return f"{m.group(1)} {unit} {suffix}".strip()
    return v.strip()


def _norm_screen(v: str) -> str:
    s = v.replace(",", ".")
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    return f"{m.group(1)} inch" if m else v.strip()


def _norm_refresh(v: str) -> str:
    m = re.search(r"(\d+)\s*[hH][zZ]", v)
    return f"{m.group(1)} Hz" if m else v.strip()


def _norm_resolution(v: str) -> str:
    aliases = {
        r"(?i)\bFHD\b|\bfull hd\b": "1920x1080 (FHD)",
        r"(?i)\bQHD\b|\bwqhd\b|\b2K\b": "2560x1440 (QHD)",
        r"(?i)\b4K\b|\bUHD\b": "3840x2160 (4K UHD)",
    }
    for pat, rep in aliases.items():
        if re.search(pat, v) and not re.search(r"\d+\s*[xX]\s*\d+", v):
            return rep
    m = re.search(r"(\d{3,4})\s*[xX×]\s*(\d{3,4})", v)
    if m:
        w, h = int(m.group(1)), int(m.group(2))
        label = {(1920, 1080): " (FHD)", (2560, 1440): " (QHD)",
                 (2560, 1600): " (WQXGA)", (3840, 2160): " (4K UHD)"}.get((w, h), "")
        return f"{w}x{h}{label}"
    return v.strip()


def _norm_os(v: str) -> str:
    s = v.strip()
    m = re.search(r"\(([^)]+)\)", s)
    if m and re.search(r"(?i)dos|windows|linux|mac", m.group(1)):
        s = m.group(1)
    if re.search(r"(?i)windows\s*11\s*pro",  s): return "Windows 11 Pro"
    if re.search(r"(?i)windows\s*11\s*home", s): return "Windows 11 Home"
    if re.search(r"(?i)windows\s*11",        s): return "Windows 11"
    if re.search(r"(?i)windows\s*10",        s): return "Windows 10"
    if re.search(r"(?i)\b(free\s*)?dos\b",   s): return "FreeDOS"
    if re.search(r"(?i)linux|ubuntu",        s): return "Linux"
    if re.search(r"(?i)macos|mac os",        s): return "macOS"
    if s.lower().strip() in ("yok", "-", "."): return ""
    return s


_NORMALIZERS = {
    "gpu": _norm_gpu, "cpu": _norm_cpu,
    "ram": _norm_ram, "gpu_vram": _norm_ram, "ram_max": _norm_ram,
    "storage": _norm_storage, "hdd": _norm_storage,
    "screen_size": _norm_screen, "refresh_rate": _norm_refresh,
    "resolution": _norm_resolution, "os": _norm_os,
}


# ─── Marka & Model Tanıma ─────────────────────────────────────────────────────

_BRAND_SERIES: dict[str, list[str]] = {
    "ASUS": ["ROG Zephyrus", "ROG Strix", "ROG Flow", "ROG Ally", "ROG",
             "TUF Gaming", "TUF", "Vivobook", "Zenbook", "ProArt"],
    "MSI": ["Katana", "Cyborg", "Sword", "Bravo", "Vector", "Raider",
            "Titan", "Stealth", "Pulse", "Crosshair", "Thin", "Modern",
            "Creator", "Prestige"],
    "Lenovo": ["Legion Pro", "Legion Slim", "Legion", "LOQE", "LOQ",
               "ThinkBook", "ThinkPad", "IdeaPad", "Yoga"],
    "HP": ["Omen Max", "Omen", "Victus", "Pavilion", "Envy", "ProBook",
           "EliteBook", "ZBook"],
    "Dell": ["Alienware", "G16", "G15", "Inspiron", "XPS", "Latitude",
             "Precision", "Vostro"],
    "Acer": ["Predator Helios", "Predator Triton", "Predator",
             "Nitro V", "Nitro", "Swift", "Aspire", "TravelMate"],
    "Casper": ["Excalibur", "Nirvana"],
    "Monster": ["Tulpar", "Abra", "Semruk", "Huma"],
    "Gigabyte": ["Aorus", "Gaming A16", "Gaming", "G5", "G6"],
    "Razer": ["Blade"],
    "Samsung": ["Galaxy Book Odyssey", "Galaxy Book", "Odyssey"],
    "Huawei": ["MateBook"],
    "Honor": ["MagicBook"],
    "Apple": ["MacBook Pro", "MacBook Air", "MacBook"],
    "Thunderobot": ["911", "Zero"],
    "Game Garaj": ["Slayer", "Hunter", "Warrior"],
}


def _brand_from_title(title: str) -> str:
    """Başlıktan marka çıkarır."""
    tu = title.upper()
    for b in _BRAND_SERIES:
        if b.upper() in tu:
            return b
    return ""


def _model_from_title(title: str, brand: str) -> str:
    """
    Başlıktan ürün serisi/modelini çıkarır.

        "Lenovo LOQ 15AHP10..."     → "LOQ"
        "MSI CYBORG 15 A13UC..."    → "Cyborg"
        "Asus ROG STRIX G16..."     → "ROG Strix"
    """
    if not title:
        return ""

    tu = title.upper()

    if brand and brand in _BRAND_SERIES:
        for series in _BRAND_SERIES[brand]:
            if series.upper() in tu:
                return series

    if not brand:
        for series_list in _BRAND_SERIES.values():
            for series in series_list:
                if series.upper() in tu:
                    return series

    if brand:
        idx = tu.find(brand.upper())
        if idx >= 0:
            rest = title[idx + len(brand):].strip()
            for word in rest.split():
                w = word.strip("-,()")
                if (len(w) >= 3
                        and not re.match(r"(?i)^(intel|amd|ryzen|core|i[3579]|"
                                         r"rtx|gtx|rx|nvidia|geforce|\d+gb|\d+tb|"
                                         r"ddr\d|ssd|hdd|win\d*|freedos)$", w)
                        and not re.match(r"^\d", w)
                        and not (len(w) > 6 and any(c.isdigit() for c in w))):
                    return w.title()

    return ""


# ─── Normalize Edilmiş Ürün ───────────────────────────────────────────────────

@dataclass
class NormalizedProduct:
    # ── Kimlik ────────────────────────────────────────────────────────
    product_id: str = ""
    url: str = ""
    title: str = ""
    price: str = ""
    price_float: float | None = None
    list_price: str = ""
    list_price_float: float | None = None
    has_discount: bool = False
    images: list[str] = field(default_factory=list)
    site: str = "hepsiburada"
    category: str = "gaming-laptop"

    # ── Marka / Model ─────────────────────────────────────────────────
    brand: str = ""
    model: str = ""
    product_type: str = ""

    # ── İşlemci ───────────────────────────────────────────────────────
    cpu: str = ""
    cpu_model: str = ""
    cpu_gen: str = ""
    cpu_speed: str = ""
    cpu_speed_max: str = ""
    cpu_cores: str = ""
    cpu_threads: str = ""
    cpu_cache: str = ""

    # ── Ekran Kartı ───────────────────────────────────────────────────
    gpu: str = ""
    gpu_vram: str = ""
    gpu_vram_type: str = ""
    gpu_chip: str = ""
    gpu_type: str = ""

    # ── Bellek ────────────────────────────────────────────────────────
    ram: str = ""
    ram_type: str = ""
    ram_speed: str = ""
    ram_max: str = ""
    ram_slots: str = ""

    # ── Depolama ──────────────────────────────────────────────────────
    storage: str = ""
    storage_type: str = ""
    storage_emmc: str = ""
    hdd: str = ""

    # ── Ekran ─────────────────────────────────────────────────────────
    screen_size: str = ""
    screen_range: str = ""
    screen_feature: str = ""
    resolution: str = ""
    panel_type: str = ""
    refresh_rate: str = ""
    brightness: str = ""
    touchscreen: str = ""

    # ── Sistem ────────────────────────────────────────────────────────
    os: str = ""
    ai_support: str = ""

    # ── Pil / Kasa ────────────────────────────────────────────────────
    battery: str = ""
    battery_life: str = ""
    weight: str = ""
    dimensions: str = ""
    thickness: str = ""
    color: str = ""

    # ── Bağlantılar ───────────────────────────────────────────────────
    ports_usb: str = ""
    ports_usbc: str = ""
    ports_usb32: str = ""
    ports_usb31: str = ""
    ports_usb30: str = ""
    ports_usb20: str = ""
    ports_thunderbolt: str = ""
    ports_hdmi: str = ""
    ports_dp: str = ""
    ports_ethernet: str = ""
    wifi: str = ""
    bluetooth: str = ""
    card_reader: str = ""
    optical_drive: str = ""

    # ── Giriş / Çevre ─────────────────────────────────────────────────
    keyboard: str = ""
    keyboard_backlight: str = ""
    keyboard_rgb: str = ""
    numpad: str = ""
    camera: str = ""
    camera_res: str = ""
    fingerprint: str = ""

    # ── Ticari ────────────────────────────────────────────────────────
    usage: str = ""
    warranty: str = ""
    warranty_type: str = ""
    origin: str = ""
    package: str = ""
    sku: str = ""

    # ── Tanınmayan alanlar ────────────────────────────────────────────
    extra: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ─── Alan Eşleme ──────────────────────────────────────────────────────────────

def _map_field(raw_key: str) -> str | None:
    """
    Ham alan adını standart şema alanına eşler.

    Sıra:
      1. Tam eşleşme             ("işlemci tipi" → cpu)
      2. En uzun alias eşleşmesi ("işlemci hızı" varken "işlemci" yakalamasın)
    """
    clean = _normalize_key(raw_key)

    if clean in _FIELD_MAP:
        return _FIELD_MAP[clean]

    best_alias, best_std = "", None
    for alias, std in _FIELD_MAP.items():
        if alias in clean and len(alias) > len(best_alias):
            best_alias, best_std = alias, std
    return best_std


# ─── Başlıktan CPU çıkarım desenleri ──────────────────────────────────────────
# Spesifikten genele — ilk eşleşen kullanılır

_CPU_PATTERNS: list[tuple[str, callable]] = [
    # Core Ultra 9 275HX
    (r"(?i)\bcore\s+ultra\s*(\d)\s*[-–]?\s*(\d{3}[a-z]{0,3})?\b",
     lambda m: f"Intel Core Ultra {m.group(1)}"
               + (f" {m.group(2).upper()}" if m.group(2) else "")),
    # Ryzen AI 7 350 / Ryzen AI 9 HX 370
    (r"(?i)\bryzen\s+ai\s+(\d)\s*(hx\s*)?[-–]?\s*(\d{3}[a-z]{0,3})\b",
     lambda m: f"AMD Ryzen AI {m.group(1)} "
               + ("HX " if m.group(2) else "") + m.group(3).upper()),
    # Core 5 210H — "i" ÖNEKİ YOK, i5'ten önce denenmeli
    (r"(?i)\bcore\s+([579])\s+(\d{3}[a-z]{1,3})\b",
     lambda m: f"Intel Core {m.group(1)} {m.group(2).upper()}"),
    # i9-14900HX
    (r"(?i)\b(i[3579])\s*[-–]?\s*(\d{4,5}[a-z]{0,3})\b",
     lambda m: f"Intel Core {m.group(1).lower()}-{m.group(2).upper()}"),
    # Ryzen 9 8945HX3D
    (r"(?i)\bryzen\s*([3579])\s*[-–]?\s*(\d{3,5}[a-z0-9]{0,4})\b",
     lambda m: f"AMD Ryzen {m.group(1)} {m.group(2).upper()}"),
]


# ─── Ana Fonksiyon ────────────────────────────────────────────────────────────

def normalize_product(
    raw_features: dict[str, str],
    title: str = "",
    url: str = "",
    price: str = "",
    price_float: float | None = None,
    list_price: str = "",
    list_price_float: float | None = None,
    has_discount: bool = False,
    images: list[str] | None = None,
    sku: str = "",
    product_id: str = "",
) -> NormalizedProduct:
    """Ham özellik sözlüğünü NormalizedProduct'a dönüştürür."""
    norm = NormalizedProduct(
        product_id=product_id, url=url, title=title,
        price=price, price_float=price_float,
        list_price=list_price, list_price_float=list_price_float,
        has_discount=has_discount,
        images=images or [], sku=sku,
    )

    _INVALID = ("belirtilmemiş", "yok", ".", "", "-", "hayır", "yoktur")

    # 1. Alan eşleme
    for raw_key, raw_val in raw_features.items():
        if not raw_val:
            continue
        std_key = _map_field(raw_key)
        str_val = str(raw_val).strip()
        if std_key and hasattr(norm, std_key):
            if getattr(norm, std_key):
                continue
            fn = _NORMALIZERS.get(std_key)
            setattr(norm, std_key, fn(str_val) if fn else str_val)
        else:
            norm.extra[raw_key] = str_val

    # 2. Marka — ithalatçı/adres sızmasını engelle
    if norm.brand:
        b = norm.brand.strip()
        if (len(b) > 28 or re.search(
                r"(?i)limited|ltd|a\.ş|as\b|inc\.|corp|house|place|"
                r"cad\.|sok\.|mah\.|no:|/\d|,", b)):
            norm.brand = _brand_from_title(title) or ""
    if not norm.brand and title:
        norm.brand = _brand_from_title(title)

    # 2b. Model serisi — kategori değil, gerçek ürün serisi
    _MODEL_JUNK = {"oyun bilgisayarları", "oyun bilgisayari", "notebook",
                   "laptop", "dizüstü", "dizüstü bilgisayar", "bilgisayar",
                   "gaming laptop", "taşınabilir bilgisayar", "belirtilmemiş"}
    if norm.model and norm.model.lower().strip() in _MODEL_JUNK:
        norm.model = ""
    if not norm.model:
        norm.model = _model_from_title(title, norm.brand)

    norm.product_type = ""

    t = title or ""

    # ── 3. CPU — "İşlemci Tipi" + "İşlemci" birleştirilir ────────────
    _cpu_full = bool(re.search(r"\d{3,}", norm.cpu or ""))

    if not _cpu_full:
        base = (norm.cpu or "").strip()
        model = (norm.cpu_model or "").strip()

        combined = ""
        if base and model and model.lower() not in _INVALID:
            combined = _norm_cpu(f"{base} {model}")
        elif model and model.lower() not in _INVALID:
            combined = _norm_cpu(model)

        # Yeterli değilse başlıktan çıkar
        if not combined or not re.search(r"\d{3,}", combined):
            for pat, fmt in _CPU_PATTERNS:
                mm = re.search(pat, t)
                if mm:
                    combined = fmt(mm)
                    break
            else:
                if base:
                    combined = base

        if combined:
            norm.cpu = combined

    # CPU değer temizliği
    if norm.cpu:
        c = norm.cpu.strip()
        _CPU_JUNK = {"ip", "ips", "intel tabanlı", "amd tabanlı", "intel",
                     "amd", "core", "yok", "belirtilmemiş", "-", "."}
        if not re.search(r"\d{3,}", c) and c.lower() in _CPU_JUNK:
            norm.cpu = ""
        if not norm.cpu:
            for pat, fmt in _CPU_PATTERNS:
                mm = re.search(pat, t)
                if mm:
                    norm.cpu = fmt(mm)
                    break

    # ── 4. GPU ───────────────────────────────────────────────────────
    _gpu_has_number = bool(re.search(r"\d{3,4}", norm.gpu or ""))

    if not norm.gpu or norm.gpu.lower().strip() in _INVALID or not _gpu_has_number:
        _NV = r"(?i)\b(rtx|gtx)\s*(\d{4})\s*(ti\s*super|super|ti|s)?\b"
        _AMD = r"(?i)\b(rx)\s*(\d{4})\s*(xtx|xt|m|s)?\b"

        def _fmt_nv(m) -> str:
            sfx = {"ti": " Ti", "super": " Super", "ti super": " Ti Super",
                   "s": " Super", "": ""}
            return (f"{m.group(1).upper()} {m.group(2)}"
                    f"{sfx.get((m.group(3) or '').strip().lower(), '')}")

        def _fmt_amd(m) -> str:
            s = (m.group(3) or "").strip().upper()
            return f"RX {m.group(2)}{(' ' + s) if s else ''}"

        found = ""
        m = re.search(_NV, t)
        if m:
            found = _fmt_nv(m)
        else:
            m = re.search(_AMD, t)
            if m:
                found = _fmt_amd(m)

        if not found:
            for key in ("Ekran Kartı", "Ekran Kartı Modeli", "Grafik Kartı",
                        "Grafik Kartı Modeli", "Ekran Kartı İşlemcisi", "GPU"):
                val = str(raw_features.get(key, ""))
                if not val:
                    continue
                m = re.search(_NV, val)
                if m:
                    found = _fmt_nv(m); break
                m = re.search(_AMD, val)
                if m:
                    found = _fmt_amd(m); break

        if not found:
            all_text = (t + " " + " ".join(
                str(v) for v in raw_features.values())).lower()
            if re.search(r"paylaşımlı|dahili ekran kartı|integrated", all_text):
                m = re.search(r"(?i)\b(radeon\s+(?:graphics|vega\s*\d*)|"
                              r"iris\s+xe|uhd\s+graphics|arc\s+\w+)", all_text)
                found = m.group(1).title() if m else "Dahili Grafik"

        if found:
            norm.gpu = found
        elif not _gpu_has_number and norm.gpu:
            norm.gpu = ""

    # ── 5. VRAM ──────────────────────────────────────────────────────
    if not norm.gpu_vram and norm.gpu:
        gm = re.search(r"(?i)(?:rtx|gtx|rx)\s*(\d{4})", t)
        if gm:
            after = t[gm.end():gm.end() + 24]
            m = re.search(r"(?i)(\d{1,2})\s*(?:GB|G)\b", after)
            if m and 2 <= int(m.group(1)) <= 32:
                norm.gpu_vram = f"{m.group(1)} GB"

    # ── 6. RAM & Depolama — başlıktan akıllı çıkarım ─────────────────
    # Sorun: "16GB 512GB SSD" gibi ardışık kapasitelerde hangisi RAM,
    # hangisi disk belirsiz. Yakınlık testi yanıltıcı — "SSD" kelimesi
    # 16GB'a da yakın görünür.
    #
    # Çözüm: kapasiteleri konumlarına göre SIRALA, sonra kural uygula:
    #   · TB → kesin disk
    #   · DDR hemen sonrasında → kesin RAM
    #   · SSD hemen sonrasında (≤6 karakter) → kesin disk
    #   · Kalan: ilk küçük değer RAM, sonraki büyük değer disk

    if not norm.ram or not norm.storage:
        caps: list[dict] = []
        # Birim + bitişik disk yazımı ("512SSD", "1TBSSD") da yakalanır
        for cm in re.finditer(
            r"(?i)\b(\d{1,4})\s*(TB|GB|G)?\s*(SSD|NVMe|HDD)?\b", t
        ):
            if not cm.group(2) and not cm.group(3):
                continue      # ne birim ne disk eki var — kapasite değil
            val = int(cm.group(1))
            unit = (cm.group(2) or "GB").upper()
            attached_disk = bool(cm.group(3))     # "512SSD" gibi bitişik
            gb = val * 1024.0 if unit == "TB" else float(val)

            # Kapasiteden HEMEN sonraki 8 karakter (yakınlık dar tutulmalı)
            tail = t[cm.end(): cm.end() + 8]
            caps.append({
                "pos": cm.start(1),
                "gb": gb,
                "unit": unit,
                "is_ddr": bool(re.match(r"(?i)\s*(DDR\d|LPDDR)", tail)),
                "is_disk": attached_disk or bool(
                    re.match(r"(?i)\s*(SSD|NVMe|HDD|M\.2)", tail)),
            })

        # GPU VRAM'i olan kapasiteyi işaretle
        vram_pos = -1
        gm = re.search(r"(?i)\b(?:rtx|gtx|rx)\s*\d{4}\s*(?:ti|super)?\s*[-–]?\s*"
                       r"(\d{1,2})\s*(?:GB|G)\b", t)
        if gm:
            vram_pos = gm.start(1)

        for c in caps:
            c["is_vram"] = vram_pos >= 0 and abs(c["pos"] - vram_pos) < 3

        usable = [c for c in caps if not c["is_vram"]]

        # ── Kesin atamalar ──
        ram_cap = next((c for c in usable if c["is_ddr"]), None)
        disk_cap = next((c for c in usable
                         if c["is_disk"] or c["unit"] == "TB"), None)

        # ── Belirsizleri konum sırasına göre çöz ──
        if ram_cap is None or disk_cap is None:
            free = [c for c in usable
                    if c is not ram_cap and c is not disk_cap]
            free.sort(key=lambda c: c["pos"])

            # RAM: 4-128 GB, TB değil — ilk uygun olan
            if ram_cap is None:
                for c in free:
                    if c["unit"] != "TB" and 4 <= c["gb"] <= 128 \
                            and not c["is_disk"]:
                        ram_cap = c
                        break

            # Disk: RAM'den sonra gelen ilk kapasite, ya da 128 GB üstü
            if disk_cap is None:
                for c in free:
                    if c is ram_cap:
                        continue
                    if ram_cap is not None and c["pos"] < ram_cap["pos"]:
                        continue
                    if c["gb"] > 128 or c["unit"] == "TB":
                        disk_cap = c
                        break
                # Hâlâ yoksa: RAM'den sonraki herhangi bir kapasite
                if disk_cap is None:
                    for c in free:
                        if c is not ram_cap and (
                                ram_cap is None or c["pos"] > ram_cap["pos"]):
                            disk_cap = c
                            break

        def _fmt_cap(gb: float, suffix: str = "") -> str:
            if gb >= 1024 and gb % 1024 == 0:
                return f"{int(gb // 1024)} TB{suffix}"
            return f"{int(gb)} GB{suffix}"

        if not norm.ram and ram_cap:
            norm.ram = _fmt_cap(ram_cap["gb"])
        if not norm.storage and disk_cap:
            norm.storage = _fmt_cap(disk_cap["gb"], " SSD")

    if not norm.ram_type:
        m = re.search(r"(?i)\b(LPDDR\d[Xx]?|DDR\d)\b", t)
        if m:
            norm.ram_type = m.group(1).upper()

    # ── 7. Ekran ─────────────────────────────────────────────────────
    if not norm.screen_size:
        m = re.search(r'(?i)\b(1[2-8][.,]?\d?)\s*(?:"|inch|inç|\'\')', t)
        if not m:
            m = re.search(r"(?i)\b(1[2-8][.,]\d)\b", t)
        if m:
            norm.screen_size = f"{m.group(1).replace(',', '.')} inch"

    if not norm.refresh_rate:
        m = re.search(r"(?i)\b(\d{2,3})\s*Hz\b", t)
        if m and 30 <= int(m.group(1)) <= 500:
            norm.refresh_rate = f"{m.group(1)} Hz"

    if not norm.resolution:
        m = re.search(r"(?i)\b(\d{3,4})\s*[xX×]\s*(\d{3,4})\b", t)
        if m:
            norm.resolution = _norm_resolution(f"{m.group(1)}x{m.group(2)}")
        elif re.search(r"(?i)\bWQXGA\b", t):
            norm.resolution = "2560x1600 (WQXGA)"
        elif re.search(r"(?i)\bQHD\b|\b2\.?5K\b", t):
            norm.resolution = "2560x1440 (QHD)"
        elif re.search(r"(?i)\b4K\b|\bUHD\b", t):
            norm.resolution = "3840x2160 (4K UHD)"
        elif re.search(r"(?i)\bFHD\b|\bfull\s*hd\b", t):
            norm.resolution = "1920x1080 (FHD)"

    # Panel tipi — başlıkta teknoloji geçiyorsa öncelikli
    m = re.search(r"(?i)\b(QD[\s-]?mini\s?led|mini[\s-]?led|QD[\s-]?OLED|"
                  r"AMOLED|OLED|Nano\s?IPS|IPS|VA|TN|LCD)\b", t)
    if m:
        norm.panel_type = m.group(1)

    # ── 8. OS ────────────────────────────────────────────────────────
    if not norm.os:
        if re.search(r"(?i)\b(free\s*)?dos\b", t):
            norm.os = "FreeDOS"
        elif re.search(r"(?i)windows\s*11\s*pro|w11\s*pro|win11\s*pro", t):
            norm.os = "Windows 11 Pro"
        elif re.search(r"(?i)windows\s*11|w11|win11", t):
            norm.os = "Windows 11"
        elif re.search(r"(?i)windows\s*10|win10", t):
            norm.os = "Windows 10"

    return norm


# ─── Serializer ───────────────────────────────────────────────────────────────

_SERIAL_FIELDS = [
    ("brand",        "brand"),
    ("model",        "model"),
    ("cpu",          "cpu"),
    ("gpu",          "gpu"),
    ("ram",          "ram"),
    ("storage",      "storage"),
    ("screen_size",  "screen"),
    ("resolution",   "resolution"),
    ("panel_type",   "panel"),
    ("refresh_rate", "refresh"),
    ("os",           "os"),
    ("gpu_vram",     "vram"),
    ("ram_type",     "ram type"),
]


def serialize(norm: NormalizedProduct, include_title: bool = True) -> str:
    """
    NormalizedProduct → embedding için metin string.
    "brand: asus | cpu: Intel Core i7-13650HX | gpu: RTX 4060 | ..."
    """
    parts: list[str] = []
    if include_title and norm.title:
        parts.append(norm.title)
    for field_key, label in _SERIAL_FIELDS:
        val = getattr(norm, field_key, "")
        if val and str(val).strip():
            parts.append(f"{label}: {str(val).strip()}")
    return " | ".join(parts)