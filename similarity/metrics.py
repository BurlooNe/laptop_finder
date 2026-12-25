"""
similarity/metrics.py
======================
Standart vektör benzerlik metrikleri.

Hepsi aynı imzayı paylaşır:
    metric(matrix: (n, d), query: (d,)) -> (n,) skor dizisi

Skorlar [0, 1] aralığına normalize edilir — yüksek = daha benzer.
Böylece farklı metrikler doğrudan karşılaştırılabilir.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


# ─── Yardımcı ─────────────────────────────────────────────────────────────────

def _l2_normalize(v: np.ndarray, axis: int = -1) -> np.ndarray:
    """L2 normalizasyon — sıfır vektörleri korunur."""
    norms = np.linalg.norm(v, axis=axis, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return v / norms


# ─── 1. Cosine Similarity ─────────────────────────────────────────────────────

def cosine_similarity(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    """
    Vektörler arasındaki açının kosinüsü.

        cos(A,B) = (A·B) / (||A|| × ||B||)

    Aralık: [-1, 1] → [0, 1]'e taşınır.
    Vektör uzunluğundan bağımsızdır — yön benzerliğini ölçer.
    Metin embedding'leri için standart seçim.
    """
    m = _l2_normalize(matrix.astype(np.float64), axis=1)
    q = _l2_normalize(query.astype(np.float64).reshape(1, -1), axis=1)[0]
    raw = m @ q                     # [-1, 1]
    return (raw + 1.0) / 2.0        # [0, 1]


def cosine_raw(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Ham cosine — [-1, 1] aralığında, normalize edilmemiş."""
    m = _l2_normalize(matrix.astype(np.float64), axis=1)
    q = _l2_normalize(query.astype(np.float64).reshape(1, -1), axis=1)[0]
    return m @ q


# ─── 2. Dot Product ───────────────────────────────────────────────────────────

def dot_product(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    """
    İç çarpım — hem yön hem büyüklük dikkate alınır.

        A·B = Σ(aᵢ × bᵢ)

    Vektörler zaten normalize ise cosine ile aynıdır.
    Normalize değilse uzun vektörlere avantaj sağlar.
    Min-max ile [0, 1]'e ölçeklenir.
    """
    m = matrix.astype(np.float64)
    q = query.astype(np.float64)
    raw = m @ q

    lo, hi = raw.min(), raw.max()
    if hi - lo < 1e-12:
        return np.full_like(raw, 0.5)
    return (raw - lo) / (hi - lo)


def dot_product_raw(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Ham iç çarpım — ölçeklenmemiş."""
    return matrix.astype(np.float64) @ query.astype(np.float64)


# ─── 3. Euclidean Distance ────────────────────────────────────────────────────

def euclidean_similarity(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    """
    Öklid (L2) mesafesi → benzerliğe çevrilir.

        d(A,B) = √(Σ(aᵢ - bᵢ)²)
        similarity = 1 / (1 + d)

    Mesafe 0 → benzerlik 1. Mesafe arttıkça benzerlik 0'a yaklaşır.
    Uzayda gerçek konum farkını ölçer.
    """
    m = matrix.astype(np.float64)
    q = query.astype(np.float64)
    dist = np.linalg.norm(m - q, axis=1)
    return 1.0 / (1.0 + dist)


def euclidean_distance(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Ham Öklid mesafesi — düşük = daha benzer."""
    return np.linalg.norm(matrix.astype(np.float64) - query.astype(np.float64), axis=1)


# ─── 4. Manhattan Distance (L1) ───────────────────────────────────────────────

def manhattan_similarity(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    """
    Manhattan (L1 / taksi) mesafesi → benzerlik.

        d(A,B) = Σ|aᵢ - bᵢ|
        similarity = 1 / (1 + d/boyut)

    Aykırı değerlere Öklid'den daha dayanıklıdır.
    """
    m = matrix.astype(np.float64)
    q = query.astype(np.float64)
    dist = np.abs(m - q).sum(axis=1)
    return 1.0 / (1.0 + dist / max(m.shape[1], 1))


# ─── 5. Chebyshev Distance (L∞) ───────────────────────────────────────────────

def chebyshev_similarity(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    """
    Chebyshev (maksimum) mesafesi → benzerlik.

        d(A,B) = max|aᵢ - bᵢ|
        similarity = 1 / (1 + d)

    Tek bir boyuttaki büyük farka duyarlıdır.
    """
    m = matrix.astype(np.float64)
    q = query.astype(np.float64)
    dist = np.abs(m - q).max(axis=1)
    return 1.0 / (1.0 + dist)


# ─── 6. Angular Similarity ────────────────────────────────────────────────────

def angular_similarity(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    """
    Açısal benzerlik — cosine'ın açı cinsinden ifadesi.

        similarity = 1 - arccos(cos_sim) / π

    Cosine'a göre daha doğrusal bir dağılım verir,
    yakın skorları birbirinden daha iyi ayırır.
    """
    cos = np.clip(cosine_raw(matrix, query), -1.0, 1.0)
    return 1.0 - np.arccos(cos) / np.pi


# ─── Kayıt ────────────────────────────────────────────────────────────────────

SIMILARITY_METRICS: dict[str, dict] = {
    "cosine": {
        "fn": cosine_similarity,
        "label": "Cosine Similarity",
        "desc": "Açı benzerliği — uzunluktan bağımsız, metin için standart",
        "formula": "cos(A,B) = A·B / (||A||·||B||)",
    },
    "dot": {
        "fn": dot_product,
        "label": "Dot Product",
        "desc": "İç çarpım — yön + büyüklük birlikte",
        "formula": "A·B = Σ(aᵢ × bᵢ)",
    },
    "euclidean": {
        "fn": euclidean_similarity,
        "label": "Euclidean Distance",
        "desc": "L2 mesafe — uzaydaki düz çizgi farkı",
        "formula": "sim = 1 / (1 + √(Σ(aᵢ-bᵢ)²))",
    },
    "manhattan": {
        "fn": manhattan_similarity,
        "label": "Manhattan Distance",
        "desc": "L1 mesafe — aykırı değerlere dayanıklı",
        "formula": "sim = 1 / (1 + Σ|aᵢ-bᵢ|/d)",
    },
    "chebyshev": {
        "fn": chebyshev_similarity,
        "label": "Chebyshev Distance",
        "desc": "L∞ mesafe — tek boyuttaki maksimum fark",
        "formula": "sim = 1 / (1 + max|aᵢ-bᵢ|)",
    },
    "angular": {
        "fn": angular_similarity,
        "label": "Angular Similarity",
        "desc": "Açısal — cosine'ın doğrusallaştırılmış hali",
        "formula": "sim = 1 - arccos(cos)/π",
    },
}


def get_metric(name: str) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """
    Args:
        name: "cosine" | "dot" | "euclidean" | "manhattan" | "chebyshev" | "angular"

    Returns:
        metric(matrix, query) -> (n,) skorlar

    Raises:
        ValueError: Bilinmeyen metrik adı
    """
    key = name.lower().strip()
    if key not in SIMILARITY_METRICS:
        raise ValueError(
            f"Bilinmeyen metrik: '{name}'. "
            f"Geçerli: {list(SIMILARITY_METRICS)}"
        )
    return SIMILARITY_METRICS[key]["fn"]


def compare_all_metrics(
    matrix: np.ndarray,
    query: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Tüm metrikleri aynı veri üzerinde çalıştırır.

    Returns:
        {"cosine": (n,) skorlar, "dot": ..., ...}
    """
    return {
        name: info["fn"](matrix, query)
        for name, info in SIMILARITY_METRICS.items()
    }