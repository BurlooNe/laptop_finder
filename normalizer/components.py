"""
normalizer/components.py
=========================
Bilgisayarın parçalarını ayrı ayrı benzerlik hesabı için tanımlar.

Her parça (component) kendi metnini üretir, kendi index'ine yerleşir,
kendi benzerlik skorunu alır.

Genel skor = tüm parça skorlarının ağırlıklı ortalaması.
"""

from __future__ import annotations

from dataclasses import dataclass

from normalizer.normalize import NormalizedProduct


@dataclass(frozen=True)
class Component:
    """Tek bir donanım parçası tanımı.

    Attributes:
        key:    Benzersiz kimlik ("gpu", "cpu", ...)
        label:  Raporda gösterilecek ad ("Ekran Kartı")
        fields: Bu parçayı oluşturan NormalizedProduct alanları
        weight: Genel skordaki ağırlığı
    """
    key: str
    label: str
    fields: tuple[str, ...]
    weight: float = 1.0


# ─── Parça Tanımları ──────────────────────────────────────────────────────────

COMPONENTS: tuple[Component, ...] = (
    Component(
        key="gpu",
        label="Ekran Kartı",
        fields=("gpu", "gpu_vram", "gpu_vram_type"),
        weight=2.0,
    ),
    Component(
        key="cpu",
        label="İşlemci",
        fields=("cpu", "cpu_gen", "cpu_cores", "cpu_threads",
                "cpu_speed", "cpu_speed_max", "cpu_cache"),
        weight=2.0,
    ),
    Component(
        key="ram",
        label="Bellek (RAM)",
        fields=("ram", "ram_type", "ram_speed", "ram_slots", "ram_max"),
        weight=2.0,
    ),
    Component(
        key="storage",
        label="Depolama",
        fields=("storage", "storage_type", "hdd", "storage_emmc"),
        weight=1.5,
    ),
    Component(
        key="screen",
        label="Ekran",
        fields=("panel_type", "screen_size", "resolution"),
        weight=1.2,
    ),
    Component(
        key="os",
        label="İşletim Sistemi",
        fields=("os",),
        weight=0.2,
    ),
    Component(
        key="brand",
        label="Marka & Model",
        fields=("brand", "model"),
        weight=1.0,
    ),
)

COMPONENT_MAP: dict[str, Component] = {c.key: c for c in COMPONENTS}
COMPONENT_KEYS: tuple[str, ...] = tuple(c.key for c in COMPONENTS)


# ─── Alan Etiketleri ──────────────────────────────────────────────────────────

_FIELD_LABELS: dict[str, str] = {
    # GPU
    "gpu": "", "gpu_vram": "bellek", "gpu_vram_type": "bellek tipi",
    # CPU
    "cpu": "", "cpu_gen": "nesil", "cpu_cores": "çekirdek",
    "cpu_threads": "thread", "cpu_speed": "hız",
    "cpu_speed_max": "max hız", "cpu_cache": "önbellek",
    # RAM
    "ram": "", "ram_type": "tip", "ram_speed": "hız",
    "ram_slots": "yuva", "ram_max": "maksimum",
    # Depolama
    "storage": "", "storage_type": "tip", "hdd": "HDD", "storage_emmc": "eMMC",
    # Ekran
    "panel_type": "panel", "screen_size": "boyut", "resolution": "çözünürlük",
    # OS
    "os": "",
    # Marka
    "brand": "marka", "model": "model",
}


# ─── Panel Tipi Normalizasyonu ────────────────────────────────────────────────
# Ekran teknolojisini standart forma getirir.
# Uzun/spesifik desenler önce gelir ki "QD-MiniLED" ile "LED" karışmasın.

_PANEL_ALIASES: list[tuple[str, str]] = [
    ("qd-miniled",   "QD-MiniLED"),
    ("qd miniled",   "QD-MiniLED"),
    ("qdminiled",    "QD-MiniLED"),
    ("qd-mini led",  "QD-MiniLED"),
    ("mini-led",     "Mini-LED"),
    ("miniled",      "Mini-LED"),
    ("mini led",     "Mini-LED"),
    ("qd-oled",      "QD-OLED"),
    ("qdoled",       "QD-OLED"),
    ("qd oled",      "QD-OLED"),
    ("amoled",       "AMOLED"),
    ("oled",         "OLED"),
    ("nano ips",     "Nano IPS"),
    ("nano-ips",     "Nano IPS"),
    ("ips-level",    "IPS"),
    ("ips level",    "IPS"),
    ("ips",          "IPS"),
    ("va panel",     "VA"),
    ("tn panel",     "TN"),
    ("lcd",          "LCD"),
    ("tft",          "TFT"),
    ("led",          "LED"),
]

# Panel tipi olmayan, çözünürlük belirten değerler
_NOT_PANEL = ("fhd", "qhd", "uhd", "4k", "2k", "wqxga", "wuxga",
              "hd+", "full hd", "1920", "2560", "3840", "1366")


def normalize_panel(raw: str) -> str:
    """
    Panel tipini standart forma getirir.

        "IPS-Level"     → "IPS"
        "QD miniLED"    → "QD-MiniLED"
        "OLED Ekran"    → "OLED"
        "FHD"           → ""          (çözünürlük, panel tipi değil)
    """
    if not raw:
        return ""
    low = raw.lower().strip()

    for alias, std in _PANEL_ALIASES:
        if alias in low:
            return std

    if any(x in low for x in _NOT_PANEL):
        return ""

    return raw.strip()


# ─── Parça Metni Üretimi ──────────────────────────────────────────────────────

def component_text(product: NormalizedProduct, comp: Component) -> str:
    """
    Bir ürünün belirli bir parçası için embedding metni üretir.

    Örnekler:
        gpu    → "Ekran Kartı: RTX 4060, bellek 8 GB, bellek tipi GDDR6"
        screen → "Ekran: panel IPS, boyut 15.6 inch, çözünürlük 1920x1080 (FHD)"
        brand  → "Marka & Model: marka Lenovo, model LOQ"

    Returns:
        Metin (parça verisi yoksa boş string)
    """
    parts: list[str] = []

    for field in comp.fields:
        val = getattr(product, field, "")
        if not val:
            continue
        sval = str(val).strip()
        if not sval or sval.lower() in ("yok", "belirtilmemiş", ".", "-", "hayır"):
            continue

        # Panel tipini normalleştir — çözünürlük değerlerini ele
        if field == "panel_type":
            sval = normalize_panel(sval)
            if not sval:
                continue

        label = _FIELD_LABELS.get(field, field.replace("_", " "))
        parts.append(f"{label} {sval}".strip() if label else sval)

    if not parts:
        return ""

    return f"{comp.label}: " + ", ".join(parts)


def all_component_texts(product: NormalizedProduct) -> dict[str, str]:
    """
    Ürünün tüm parçaları için metinleri üretir.

    Returns:
        {"gpu": "Ekran Kartı: RTX 4060, bellek 8 GB", "cpu": "...", ...}
        Boş parçalar da dahil (değeri "" olur).
    """
    return {c.key: component_text(product, c) for c in COMPONENTS}