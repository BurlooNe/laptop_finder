"""
normalizer/text_norm.py
========================
Genel metin normalizasyon katmanı.

Mevcut normalize.py alan bazlı çalışır (GPU, CPU, RAM için özel kurallar).
Bu modül ise HER metne uygulanan alt seviye temizlik yapar:

  1. Unicode normalizasyonu (NFKC)
  2. Küçük harfe çevirme (Türkçe I/İ duyarlı)
  3. Noktalama düzenleme
  4. Boşluk temizleme
  5. Sayı formatı standartlaştırma (1.234,56 → 1234.56)
  6. Birim normalizasyonu (16gb → 16 gb)
  7. Gürültü filtreleme (ürün kodları, pazarlama kelimeleri)

Kullanım:
    from normalizer.text_norm import TextNormalizer

    tn = TextNormalizer()
    clean = tn.normalize("ASUS  ROG   16GB DDR5!!! (HEDİYELİ)")
    # → "asus rog 16 gb ddr5"
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


# ─── Türkçe karakter eşlemesi ─────────────────────────────────────────────────
# Python'un .lower() metodu Türkçe I → i dönüşümünü yanlış yapar.

# İ → i her zaman doğru (Türkçe'de de İngilizce'de de)
# I → ı sadece Türkçe kelimelerde doğru; marka/teknik terimlerde yanlış
_TR_LOWER_SAFE = str.maketrans({
    "İ": "i", "Ş": "ş", "Ğ": "ğ",
    "Ü": "ü", "Ö": "ö", "Ç": "ç",
})

# Türkçe olduğu kesin kelimeler için tam eşleme
_TR_LOWER_FULL = str.maketrans({
    "I": "ı", "İ": "i", "Ş": "ş", "Ğ": "ğ",
    "Ü": "ü", "Ö": "ö", "Ç": "ç",
})

# Bu harfleri içeren kelime kesinlikle Türkçedir
_TR_MARKERS = set("şğüöçıŞĞÜÖÇI")


def _smart_lower(text: str) -> str:
    """
    Kelime bazlı akıllı küçültme.

    Kelimede Türkçe'ye özgü harf (ş,ğ,ü,ö,ç) varsa → I'yı ı yapar
    Yoksa (Intel, MSI, IPS gibi)                   → I'yı i yapar
    """
    out: list[str] = []
    for word in text.split(" "):
        has_tr = any(c in "şğüöçŞĞÜÖÇ" for c in word)
        if has_tr:
            out.append(word.translate(_TR_LOWER_FULL).lower())
        else:
            out.append(word.translate(_TR_LOWER_SAFE).lower())
    return " ".join(out)

_TR_ASCII = str.maketrans({
    "ı": "i", "İ": "i", "ş": "s", "Ş": "s",
    "ğ": "g", "Ğ": "g", "ü": "u", "Ü": "u",
    "ö": "o", "Ö": "o", "ç": "c", "Ç": "c",
})


# ─── Gürültü desenleri ────────────────────────────────────────────────────────

# Üretici ürün kodları: 83JE00JLTR, QZ8EY, FA608UM-RV131
_PRODUCT_CODE_RE = re.compile(
    r"\b(?="
    r"[a-z0-9-]*\d)"           # en az bir rakam içersin
    r"(?=[a-z0-9-]*[a-z])"     # en az bir harf içersin
    r"[a-z0-9-]{5,}\b",
    re.IGNORECASE,
)

# Bilinen donanım desenleri — bunlar ürün kodu SAYILMAZ
_HARDWARE_WHITELIST = re.compile(
    r"^(?:"
    r"rtx\d{3,4}|gtx\d{3,4}|rx\d{3,4}|"           # GPU
    r"i[3579]-?\d{4,5}[a-z]{0,3}|"                # Intel CPU
    r"\d{4,5}[a-z]{1,3}|"                         # 13650HX, 7735HS
    r"ddr\d[a-z]*|lpddr\d[a-z]*|"                 # RAM tipi
    r"\d+x\d+|"                                   # çözünürlük
    r"win\d+[a-z]*|w\d+|"                         # Windows
    r"usb\d?[a-z]*|hdmi\d*|"                      # portlar
    r"wifi\d*|bluetooth\d*"
    r")$",
    re.IGNORECASE,
)

# Pazarlama / satış kelimeleri
_MARKETING_WORDS = {
    "hediyeli", "hediye", "kampanya", "kampanyalı", "indirim", "indirimli",
    "fırsat", "fırsatı", "ücretsiz", "bedava", "özel", "yeni", "sıfır",
    "orijinal", "garantili", "faturalı", "kutulu", "outlet", "teşhir",
    "stokta", "hızlı", "kargo", "kargoya", "ücretsizkargo",
    "taksit", "taksitli", "vade", "peşin", "avantaj", "avantajlı",
    "en", "ucuz", "uygun", "kaliteli", "süper", "muhteşem",
    # ASCII varyantları (aksan kaybı durumları için)
    "hediyeli", "hedıyelı", "hediyeli", "ucretsiz", "ücretsiz",
    "indirimli", "ındırımlı", "indirim", "ındırım",
    "kampanyali", "kampanyalı", "firsat", "fırsat",
    "orjinal", "orijinal", "garantili", "garantı",
}

# Anlamsız / boş değerler
_NULL_VALUES = {
    "yok", "belirtilmemiş", "belirtilmemis", "-", ".", "..", "...",
    "n/a", "na", "none", "null", "bilinmiyor", "diğer", "diger",
    "hayır", "hayir", "yoktur",
}


# ─── Birim normalizasyonu ─────────────────────────────────────────────────────

_UNIT_PATTERNS: list[tuple[re.Pattern, str]] = [
    # Kapasite
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:gb|gigabyte|giga\s*byte)\b", re.I), r"\1 gb"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:tb|terabyte|tera\s*byte)\b", re.I), r"\1 tb"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:mb|megabyte)\b", re.I), r"\1 mb"),
    # Frekans
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:ghz|gigahertz)\b", re.I), r"\1 ghz"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:mhz|megahertz)\b", re.I), r"\1 mhz"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:hz|hertz)\b", re.I), r"\1 hz"),
    # Uzunluk
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:inç|inch|\"|''|in)\b", re.I), r"\1 inch"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:mm|milimetre)\b", re.I), r"\1 mm"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:cm|santimetre)\b", re.I), r"\1 cm"),
    # Ağırlık
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:kg|kilogram)\b", re.I), r"\1 kg"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:gr|gram)\b", re.I), r"\1 g"),
    # Güç
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:w|watt|wat)\b", re.I), r"\1 w"),
    (re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:wh|watt\s*saat)\b", re.I), r"\1 wh"),
    # Çözünürlük — x etrafındaki boşlukları kaldır
    (re.compile(r"(\d{3,4})\s*[x×]\s*(\d{3,4})", re.I), r"\1x\2"),
]


# ─── Sayı formatı ─────────────────────────────────────────────────────────────

# Türkçe format: 1.234,56 → 1234.56
_TR_NUMBER_RE = re.compile(r"\b(\d{1,3}(?:\.\d{3})+)(?:,(\d+))?\b")
# Basit virgüllü ondalık: 15,6 → 15.6
_TR_DECIMAL_RE = re.compile(r"\b(\d+),(\d+)\b")


def _normalize_numbers(text: str) -> str:
    """
    Türkçe sayı formatını standarda çevirir.

        1.234,56  →  1234.56
        15,6      →  15.6
        1.000     →  1000
    """
    def _thousands(m: re.Match) -> str:
        whole = m.group(1).replace(".", "")
        frac = m.group(2)
        return f"{whole}.{frac}" if frac else whole

    text = _TR_NUMBER_RE.sub(_thousands, text)
    text = _TR_DECIMAL_RE.sub(r"\1.\2", text)
    return text


# ─── Ana sınıf ────────────────────────────────────────────────────────────────

@dataclass
class NormalizeOptions:
    """Normalizasyon adımlarının açık/kapalı durumu."""
    unicode_nfkc: bool = True
    lowercase: bool = True
    turkish_aware: bool = True      # Türkçe I/İ duyarlı küçültme
    ascii_fold: bool = False        # ı→i, ş→s (arama toleransı için)
    normalize_numbers: bool = True
    normalize_units: bool = True
    strip_punctuation: bool = True
    collapse_whitespace: bool = True
    remove_null_values: bool = True
    remove_marketing: bool = True
    remove_product_codes: bool = False   # varsayılan kapalı — bilgi kaybı olabilir
    min_token_length: int = 1


class TextNormalizer:
    """
    Yapılandırılabilir metin normalizasyon zinciri.

    Args:
        options: Hangi adımların uygulanacağı

    Örnek:
        tn = TextNormalizer()
        tn.normalize("ASUS  ROG   16GB DDR5!!! (HEDİYELİ)")
        → "asus rog 16 gb ddr5"

        tn_strict = TextNormalizer(NormalizeOptions(remove_product_codes=True))
        tn_strict.normalize("Lenovo LOQ 83JE00JLTR RTX 4060")
        → "lenovo loq rtx 4060"
    """

    def __init__(self, options: NormalizeOptions | None = None) -> None:
        self.opt = options or NormalizeOptions()
        self._stats = {
            "processed": 0,
            "removed_marketing": 0,
            "removed_codes": 0,
            "removed_null": 0,
        }

    # ── Ana giriş ─────────────────────────────────────────────────────────────

    def normalize(self, text: str) -> str:
        """Tam normalizasyon zincirini uygular."""
        if not text:
            return ""

        s = str(text)
        self._stats["processed"] += 1

        # 1. Unicode NFKC — birleşik karakterleri ayrıştırır,
        #    tam genişlikli karakterleri normale çevirir
        if self.opt.unicode_nfkc:
            s = unicodedata.normalize("NFKC", s)

        # 2. Küçük harf
        # 2. Küçük harf — Türkçe duyarlı, kelime bazlı
        if self.opt.lowercase:
            s = _smart_lower(s) if self.opt.turkish_aware else s.lower()

        # 3. ASCII katlama (isteğe bağlı)
        if self.opt.ascii_fold:
            s = s.translate(_TR_ASCII)

        # 4. Sayı formatı
        if self.opt.normalize_numbers:
            s = _normalize_numbers(s)

        # 5. Birimler
        if self.opt.normalize_units:
            s = self._normalize_units(s)

        # 6. Noktalama
        if self.opt.strip_punctuation:
            s = self._clean_punctuation(s)

        # 7. Token filtreleme
        s = self._filter_tokens(s)

        # 8. Boşluk
        if self.opt.collapse_whitespace:
            s = re.sub(r"\s+", " ", s).strip()

        return s

    def normalize_batch(self, texts: list[str]) -> list[str]:
        return [self.normalize(t) for t in texts]

    def normalize_dict(self, d: dict[str, str]) -> dict[str, str]:
        """
        Sözlüğün hem anahtarlarını hem değerlerini normalize eder.
        Boş değerli anahtarlar atılır.
        """
        out: dict[str, str] = {}
        for k, v in d.items():
            nk = self.normalize(k)
            nv = self.normalize(str(v))
            if nk and nv:
                out[nk] = nv
        return out

    # ── Alt adımlar ───────────────────────────────────────────────────────────

    @staticmethod
    def _normalize_units(text: str) -> str:
        """Birim yazımlarını standarda çevirir."""
        for pattern, repl in _UNIT_PATTERNS:
            text = pattern.sub(repl, text)
        return text

    @staticmethod
    def _clean_punctuation(text: str) -> str:
        """
        Noktalamayı temizler ama anlamlı olanları korur:
          - Tire   → model isimlerinde önemli (i7-13650HX)
          - Nokta  → ondalık sayılarda önemli (15.6)
          - x      → çözünürlükte önemli (1920x1080)
        """
        # Parantez ve süslü içerikleri koru ama parantezleri kaldır
        text = re.sub(r"[()\[\]{}]", " ", text)

        # Tekrar eden noktalama
        text = re.sub(r"[!?]{1,}", " ", text)
        text = re.sub(r"[;:,]{1,}", " ", text)
        text = re.sub(r'["\'`´“”‘’]', " ", text)
        text = re.sub(r"[|/\\]", " ", text)
        text = re.sub(r"[*&^%$#@~_+=<>]", " ", text)

        # Kelime sonundaki noktayı kaldır ama ondalığı koru
        text = re.sub(r"(?<![0-9])\.(?![0-9])", " ", text)

        # Yalnız kalan tireleri kaldır (kelime içindekiler kalsın)
        text = re.sub(r"(?<![a-z0-9])-(?![a-z0-9])", " ", text, flags=re.I)
        text = re.sub(r"\s-\s", " ", text)

        return text

    def _filter_tokens(self, text: str) -> str:
        """Gürültü tokenlerini eler."""
        tokens = text.split()
        kept: list[str] = []

        for t in tokens:
            tc = t.strip("-.")
            if not tc:
                continue

            # Kısa token filtresi — ama saf rakamlar her zaman korunur
            # ("Ryzen 7", "1 TB" gibi ifadelerde rakam anlam taşır)
            if len(tc) < self.opt.min_token_length and not tc.isdigit():
                continue

            if self.opt.remove_null_values and tc in _NULL_VALUES:
                self._stats["removed_null"] += 1
                continue

            if self.opt.remove_marketing and tc in _MARKETING_WORDS:
                self._stats["removed_marketing"] += 1
                continue

            if self.opt.remove_product_codes and self._is_product_code(tc):
                self._stats["removed_codes"] += 1
                continue

            kept.append(tc)

        return " ".join(kept)

    @staticmethod
    def _is_product_code(token: str) -> bool:
        """
        Ürün kodu mu, anlamlı donanım terimi mi?

        Ürün kodu   : 83JE00JLTR, QZ8EY, FA608UM-RV131
        Donanım     : RTX4060, i7-13650HX, DDR5, 1920x1080
        """
        if _HARDWARE_WHITELIST.match(token):
            return False
        if not _PRODUCT_CODE_RE.fullmatch(token):
            return False

        # Uzun ve rakam-harf karışık → büyük ihtimalle ürün kodu
        digits = sum(c.isdigit() for c in token)
        letters = sum(c.isalpha() for c in token)

        # Kısa ama rakam-harf karışık kodlar da yakalanmalı (QZ8EY)
        if len(token) >= 5 and digits >= 1 and letters >= 2:
            # Ardışık harf bloğu 4+ ise muhtemelen normal kelime
            longest_alpha = max(
                (len(m) for m in re.findall(r"[a-z]+", token)), default=0
            )
            if longest_alpha >= 5:
                return False
            return True
        return False

    # ── İstatistik ────────────────────────────────────────────────────────────

    @property
    def stats(self) -> dict:
        return dict(self._stats)

    def reset_stats(self) -> None:
        for k in self._stats:
            self._stats[k] = 0


# ─── Hazır profiller ──────────────────────────────────────────────────────────

def default_normalizer() -> TextNormalizer:
    """Genel amaçlı — ürün kodları korunur."""
    return TextNormalizer()


def strict_normalizer() -> TextNormalizer:
    """Agresif temizlik — ürün kodları ve pazarlama kelimeleri atılır."""
    return TextNormalizer(NormalizeOptions(
        remove_product_codes=True,
        remove_marketing=True,
        min_token_length=2,
    ))


def search_normalizer() -> TextNormalizer:
    """Arama için — ASCII katlamalı, aksan farkını yok sayar."""
    return TextNormalizer(NormalizeOptions(
        ascii_fold=True,
        remove_product_codes=False,
        min_token_length=1,
    ))