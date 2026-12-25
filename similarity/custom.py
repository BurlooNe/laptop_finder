"""
similarity/custom.py
=====================
Probleme özel geliştirilmiş benzerlik algoritmaları.

Hazır metriklerden farkı: ürün metninin YAPISINI kullanırlar.
Sadece vektörlere değil, ham metne ve alan bilgisine de bakarlar.

Algoritmalar:
  1. Jaccard         — token kümesi kesişimi
  2. N-gram          — karakter n-gram örtüşmesi (yazım varyantlarına dayanıklı)
  3. Weighted Field  — alan bazlı ağırlıklı eşleşme (RTX 4060 = RTX 4060 → tam puan)
  4. Numeric-Aware   — sayısal değerlerin yakınlığı (16 GB vs 32 GB = kısmi puan)
  5. Hybrid          — embedding + Jaccard + numeric karışımı
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Callable

import numpy as np


# ─── Tokenizasyon ─────────────────────────────────────────────────────────────

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_NUM_UNIT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(gb|tb|mb|hz|inch|inç|mhz|ghz|w|kg|g)?",
                          re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    """Metni küçük harfli token listesine böler."""
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


def token_set(text: str) -> set[str]:
    return set(tokenize(text))


def extract_numbers(text: str) -> list[tuple[float, str]]:
    """
    Metinden sayı + birim çiftleri çıkarır.

        "16 GB DDR5 5600 MHz" → [(16.0, 'gb'), (5600.0, 'mhz')]
    """
    out: list[tuple[float, str]] = []
    for m in _NUM_UNIT_RE.finditer(text or ""):
        try:
            val = float(m.group(1).replace(",", "."))
            unit = (m.group(2) or "").lower()
            out.append((val, unit))
        except ValueError:
            continue
    return out


# ─── 1. Jaccard Similarity ────────────────────────────────────────────────────

def jaccard_similarity(text_a: str, text_b: str) -> float:
    """
    İki metnin token kümelerinin örtüşme oranı.

        J(A,B) = |A ∩ B| / |A ∪ B|

    Örnek:
        "RTX 4060 8 GB"  vs  "RTX 4060 6 GB"
        kesişim = {rtx, 4060, gb} = 3
        birleşim = {rtx, 4060, 8, 6, gb} = 5
        J = 3/5 = 0.60

    Güçlü yanı: kelime sırasından bağımsız, hızlı.
    Zayıf yanı: anlamsal yakınlığı görmez (RTX 4060 ≈ RTX 4070 anlamaz).
    """
    a, b = token_set(text_a), token_set(text_b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def weighted_jaccard(text_a: str, text_b: str) -> float:
    """
    Token frekanslarını da hesaba katan Jaccard.

        J_w(A,B) = Σmin(aᵢ,bᵢ) / Σmax(aᵢ,bᵢ)

    Tekrar eden tokenler ağırlık kazanır.
    """
    ca, cb = Counter(tokenize(text_a)), Counter(tokenize(text_b))
    if not ca and not cb:
        return 1.0
    keys = set(ca) | set(cb)
    if not keys:
        return 0.0
    num = sum(min(ca[k], cb[k]) for k in keys)
    den = sum(max(ca[k], cb[k]) for k in keys)
    return num / den if den else 0.0


# ─── 2. N-gram Similarity ─────────────────────────────────────────────────────

def char_ngrams(text: str, n: int = 3) -> set[str]:
    """Karakter n-gram kümesi üretir."""
    s = re.sub(r"\s+", " ", (text or "").lower().strip())
    if len(s) < n:
        return {s} if s else set()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def ngram_similarity(text_a: str, text_b: str, n: int = 3) -> float:
    """
    Karakter n-gram örtüşmesi (Dice katsayısı).

        sim = 2 × |A ∩ B| / (|A| + |B|)

    Örnek (n=3):
        "RTX4060"  → {rtx, tx4, x40, 406, 060}
        "RTX 4060" → {rtx, tx , x 4, ' 40', 406, 060}
        Ortak: {rtx, 406, 060} → yüksek skor

    Güçlü yanı: yazım varyantlarına dayanıklı
                ("RTX4060" ile "RTX 4060" yakın çıkar).
    Zayıf yanı: uzun metinlerde gürültü artar.
    """
    a, b = char_ngrams(text_a, n), char_ngrams(text_b, n)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return 2 * len(a & b) / (len(a) + len(b))


# ─── 3. Weighted Field Similarity ─────────────────────────────────────────────

def weighted_field_similarity(
    fields_a: dict[str, str],
    fields_b: dict[str, str],
    weights: dict[str, float] | None = None,
) -> tuple[float, dict[str, float]]:
    """
    Alan bazlı ağırlıklı eşleşme.

    Her alan için:
      - Tam eşleşme        → 1.00
      - Sayısal yakınlık   → oransal puan
      - Token örtüşmesi    → Jaccard
      - N-gram örtüşmesi   → Dice

    Alan skoru = bu dördünün en yükseği.
    Genel skor = Σ(alan_skoru × ağırlık) / Σ(ağırlık)

    Örnek:
        A: {gpu: "RTX 4060", ram: "16 GB"}
        B: {gpu: "RTX 4060", ram: "32 GB"}
        gpu → 1.00 (tam eşleşme)
        ram → 0.50 (16/32 oranı)
        ağırlık gpu=2, ram=1.5 → (1.0*2 + 0.5*1.5)/3.5 = 0.786

    Returns:
        (genel_skor, {alan: skor})
    """
    weights = weights or {}
    per_field: dict[str, float] = {}

    keys = set(fields_a) | set(fields_b)
    total_w = 0.0
    weighted_sum = 0.0

    for k in keys:
        va = (fields_a.get(k) or "").strip()
        vb = (fields_b.get(k) or "").strip()
        if not va or not vb:
            continue

        score = _field_score(va, vb)
        w = weights.get(k, 1.0)
        per_field[k] = score
        weighted_sum += score * w
        total_w += w

    overall = weighted_sum / total_w if total_w > 0 else 0.0
    return overall, per_field


def _field_score(a: str, b: str) -> float:
    """Tek bir alan için en iyi eşleşme skoru."""
    la, lb = a.lower().strip(), b.lower().strip()

    # Tam eşleşme
    if la == lb:
        return 1.0

    candidates = [
        jaccard_similarity(a, b),
        ngram_similarity(a, b, n=3),
    ]

    # Sayısal yakınlık
    num_score = numeric_similarity(a, b)
    if num_score is not None:
        candidates.append(num_score)

    return max(candidates)


# ─── 4. Numeric-Aware Similarity ──────────────────────────────────────────────

def numeric_similarity(text_a: str, text_b: str) -> float | None:
    """
    Sayısal değerlerin oransal yakınlığı.

        sim = min(a,b) / max(a,b)

    Örnek:
        "16 GB" vs "32 GB" → 16/32 = 0.50
        "8 GB"  vs "8 GB"  → 1.00
        "512 GB SSD" vs "1 TB SSD" → birim çevrimi sonrası 512/1024 = 0.50

    Returns:
        Skor, veya sayı bulunamazsa None
    """
    na, nb = extract_numbers(text_a), extract_numbers(text_b)
    if not na or not nb:
        return None

    # Birim bazında eşleştir
    scores: list[float] = []
    unit_map_a = _to_base_units(na)
    unit_map_b = _to_base_units(nb)

    common = set(unit_map_a) & set(unit_map_b)
    if not common:
        # Birimsiz karşılaştırma — ilk sayıları kıyasla
        a_val, b_val = na[0][0], nb[0][0]
        if a_val == 0 and b_val == 0:
            return 1.0
        lo, hi = min(a_val, b_val), max(a_val, b_val)
        return lo / hi if hi > 0 else 0.0

    for unit in common:
        a_val, b_val = unit_map_a[unit], unit_map_b[unit]
        if a_val == 0 and b_val == 0:
            scores.append(1.0)
            continue
        lo, hi = min(a_val, b_val), max(a_val, b_val)
        scores.append(lo / hi if hi > 0 else 0.0)

    return float(np.mean(scores)) if scores else None


_UNIT_BASE = {
    "tb": ("gb", 1024.0), "gb": ("gb", 1.0), "mb": ("gb", 1 / 1024.0),
    "ghz": ("mhz", 1000.0), "mhz": ("mhz", 1.0),
    "inch": ("inch", 1.0), "inç": ("inch", 1.0),
    "hz": ("hz", 1.0), "w": ("w", 1.0), "kg": ("kg", 1.0), "g": ("kg", 0.001),
}


def _to_base_units(pairs: list[tuple[float, str]]) -> dict[str, float]:
    """Birimleri ortak tabana çevirir (TB→GB, GHz→MHz)."""
    out: dict[str, float] = {}
    for val, unit in pairs:
        if not unit:
            continue
        base, factor = _UNIT_BASE.get(unit, (unit, 1.0))
        out[base] = max(out.get(base, 0.0), val * factor)
    return out


# ─── 5. Hybrid Similarity ─────────────────────────────────────────────────────

def hybrid_similarity(
    embedding_score: float,
    text_a: str,
    text_b: str,
    w_embedding: float = 0.55,
    w_jaccard: float = 0.15,
    w_ngram: float = 0.15,
    w_numeric: float = 0.15,
) -> tuple[float, dict[str, float]]:
    """
    Embedding + sözlüksel + sayısal benzerliğin ağırlıklı karışımı.

    Neden hibrit?
      - Embedding anlamsal yakınlığı yakalar ama sayıları zayıf ayırt eder
        ("16 GB" ile "32 GB" ona çok benzer görünür)
      - Jaccard/N-gram tam eşleşmeleri ödüllendirir
      - Numeric sayısal farkı doğru ölçer

    Üçünü birleştirince hem anlam hem kesinlik korunur.

    Örnek:
        embedding = 0.92  (model ikisini çok benzer buldu)
        jaccard   = 0.60
        ngram     = 0.71
        numeric   = 0.50  (16 GB vs 32 GB)
        → hybrid = 0.92*.55 + 0.60*.15 + 0.71*.15 + 0.50*.15 = 0.778

    Returns:
        (hibrit_skor, {bileşen: skor})
    """
    j = jaccard_similarity(text_a, text_b)
    n = ngram_similarity(text_a, text_b, n=3)
    num = numeric_similarity(text_a, text_b)

    parts = {
        "embedding": embedding_score,
        "jaccard": j,
        "ngram": n,
    }

    total_w = w_embedding + w_jaccard + w_ngram
    score = (embedding_score * w_embedding + j * w_jaccard + n * w_ngram)

    if num is not None:
        parts["numeric"] = num
        score += num * w_numeric
        total_w += w_numeric

    return score / total_w if total_w else 0.0, parts


# ─── 6. TF-IDF Ağırlıklı Benzerlik ────────────────────────────────────────────

class TfidfSimilarity:
    """
    Korpus üzerinden TF-IDF hesaplayıp cosine benzerlik veren sınıf.

    Nadir tokenler (örn. "5060") yaygın tokenlerden ("gb", "ekran")
    daha ayırt edici sayılır — bu da eşleşme kalitesini artırır.

    Kullanım:
        tfidf = TfidfSimilarity()
        tfidf.fit(tum_urun_metinleri)
        skorlar = tfidf.similarity(sorgu_metni)   # (n,) dizi
    """

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray | None = None
        self._matrix: np.ndarray | None = None
        self._docs: list[str] = []

    def fit(self, documents: list[str]) -> "TfidfSimilarity":
        """Korpusu öğrenir, TF-IDF matrisini kurar."""
        self._docs = documents
        tokenized = [tokenize(d) for d in documents]

        vocab: dict[str, int] = {}
        for toks in tokenized:
            for t in toks:
                if t not in vocab:
                    vocab[t] = len(vocab)
        self._vocab = vocab

        n_docs, n_vocab = len(documents), len(vocab)
        if n_vocab == 0:
            self._matrix = np.zeros((n_docs, 0))
            self._idf = np.zeros(0)
            return self

        # Document frequency
        df = np.zeros(n_vocab)
        tf = np.zeros((n_docs, n_vocab))
        for i, toks in enumerate(tokenized):
            counts = Counter(toks)
            for t, c in counts.items():
                j = vocab[t]
                tf[i, j] = c
                df[j] += 1

        # Smooth IDF
        self._idf = np.log((1 + n_docs) / (1 + df)) + 1.0

        # TF normalize + IDF
        tf_sum = tf.sum(axis=1, keepdims=True)
        tf_sum = np.where(tf_sum == 0, 1.0, tf_sum)
        mat = (tf / tf_sum) * self._idf

        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self._matrix = mat / norms
        return self

    def similarity(self, query: str) -> np.ndarray:
        """Sorgu metnine karşı tüm dökümanların TF-IDF cosine skoru."""
        if self._matrix is None or self._idf is None:
            raise RuntimeError("Önce fit() çağırın.")
        if self._matrix.shape[1] == 0:
            return np.zeros(len(self._docs))

        vec = np.zeros(len(self._vocab))
        counts = Counter(tokenize(query))
        total = sum(counts.values()) or 1
        for t, c in counts.items():
            j = self._vocab.get(t)
            if j is not None:
                vec[j] = (c / total) * self._idf[j]

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm

        return self._matrix @ vec


# ─── Kayıt ────────────────────────────────────────────────────────────────────

CUSTOM_METRICS: dict[str, dict] = {
    "jaccard": {
        "fn": jaccard_similarity,
        "label": "Jaccard Similarity",
        "desc": "Token kümesi kesişim/birleşim oranı",
        "formula": "J(A,B) = |A∩B| / |A∪B|",
        "type": "text",
    },
    "weighted_jaccard": {
        "fn": weighted_jaccard,
        "label": "Weighted Jaccard",
        "desc": "Token frekanslarını hesaba katan Jaccard",
        "formula": "Σmin(aᵢ,bᵢ) / Σmax(aᵢ,bᵢ)",
        "type": "text",
    },
    "ngram": {
        "fn": ngram_similarity,
        "label": "N-gram (Dice)",
        "desc": "Karakter 3-gram örtüşmesi — yazım varyantlarına dayanıklı",
        "formula": "2×|A∩B| / (|A|+|B|)",
        "type": "text",
    },
    "numeric": {
        "fn": numeric_similarity,
        "label": "Numeric-Aware",
        "desc": "Sayısal değerlerin oransal yakınlığı (birim çevrimli)",
        "formula": "min(a,b) / max(a,b)",
        "type": "text",
    },
}


def get_custom_metric(name: str) -> Callable:
    key = name.lower().strip()
    if key not in CUSTOM_METRICS:
        raise ValueError(
            f"Bilinmeyen özel metrik: '{name}'. Geçerli: {list(CUSTOM_METRICS)}"
        )
    return CUSTOM_METRICS[key]["fn"]