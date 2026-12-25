"""
vector_index/component_index.py
================================
Parça bazlı index yönetimi.

Bellek optimizasyonları:
  · float16 depolama    → RAM/disk yarıya iner (doğruluk kaybı ~0.001)
  · mmap ile yükleme    → dosya diskte kalır, RAM'e kopyalanmaz
  · lazy component load → sadece kullanılan parçalar belleğe alınır

Yapı:
    index/<model_key>/
        gpu/vectors.npy, gpu/valid.npy
        cpu/vectors.npy, cpu/valid.npy
        ...
        _meta.json      → ürün ID'leri + metadata
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from config.logger import get_logger
from config.settings import VECTOR_DTYPE, USE_MMAP
from normalizer.components import COMPONENT_KEYS

logger = get_logger(__name__)

_STORE_DTYPE = np.float16 if VECTOR_DTYPE == "float16" else np.float32


class ComponentIndex:
    """
    Tek bir model için tüm parçaların index'lerini tutar.

    Kullanım (oluşturma):
        ci = ComponentIndex("multilingual-e5-base")
        ci.build(vectors_by_component, valid_by_component, ids, metadata)
        ci.save(index_dir)

    Kullanım (arama):
        ci = ComponentIndex("multilingual-e5-base")
        ci.load(index_dir)
        scores = ci.search_all(query_vectors, metric_fn=cosine_similarity)
    """

    def __init__(self, model_key: str) -> None:
        self._model_key = model_key
        self._vectors: dict[str, np.ndarray] = {}
        self._valid_mask: dict[str, np.ndarray] = {}
        self._ids: list[str] = []
        self._meta: dict[str, dict] = {}
        self._dir: Path | None = None
        self._available: list[str] = []     # diskte hangi parçalar var

    # ── Oluşturma ─────────────────────────────────────────────────────────────

    def build(
        self,
        vectors_by_component: dict[str, np.ndarray],
        valid_by_component: dict[str, np.ndarray],
        product_ids: list[str],
        metadata: list[dict],
    ) -> None:
        """
        Args:
            vectors_by_component: {"gpu": (n,dim) array, ...}
            valid_by_component:   {"gpu": (n,) bool array}
            product_ids:          n uzunluğunda ürün ID listesi
            metadata:             n uzunluğunda metadata listesi
        """
        self._ids = list(product_ids)
        self._meta = {pid: m for pid, m in zip(product_ids, metadata)}

        for ckey, vecs in vectors_by_component.items():
            if vecs is None or len(vecs) == 0:
                continue
            # L2 normalize (float32'de yap, sonra float16'ya indir)
            v32 = vecs.astype(np.float32)
            norms = np.linalg.norm(v32, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            self._vectors[ckey] = (v32 / norms).astype(_STORE_DTYPE)
            self._valid_mask[ckey] = valid_by_component.get(
                ckey, np.ones(len(vecs), dtype=bool)
            )

        self._available = list(self._vectors.keys())
        total = sum(int(m.sum()) for m in self._valid_mask.values())
        mem = sum(v.nbytes for v in self._vectors.values()) / 1024 / 1024
        logger.info(
            f"[{self._model_key}] ComponentIndex: {len(self._ids)} ürün, "
            f"{len(self._vectors)} parça, {total} dolu vektör, "
            f"{mem:.1f} MB ({VECTOR_DTYPE})"
        )

    # ── Kayıt / Yükleme ───────────────────────────────────────────────────────

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)

        for ckey, vecs in self._vectors.items():
            cdir = d / ckey
            cdir.mkdir(exist_ok=True)
            np.save(str(cdir / "vectors.npy"), vecs)
            np.save(str(cdir / "valid.npy"), self._valid_mask[ckey])

        (d / "_meta.json").write_text(
            json.dumps({
                "model_key": self._model_key,
                "dtype": VECTOR_DTYPE,
                "ids": self._ids,
                "meta": self._meta,
                "components": list(self._vectors.keys()),
            }, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info(f"[{self._model_key}] Index kaydedildi: {d}")

    def load(self, directory: str | Path, lazy: bool = True) -> None:
        """
        Index'i yükler.

        Args:
            lazy: True → vektörler ilk kullanımda mmap ile açılır
                  False → hepsi hemen belleğe alınır
        """
        d = Path(directory)
        meta_path = d / "_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"_meta.json bulunamadı: {d}")

        data = json.loads(meta_path.read_text("utf-8"))
        self._ids = data["ids"]
        self._meta = data["meta"]
        self._dir = d
        self._available = data.get("components", list(COMPONENT_KEYS))

        if not lazy:
            for ckey in self._available:
                self._load_component(ckey)

        logger.info(
            f"[{self._model_key}] Index yüklendi: {len(self._ids)} ürün, "
            f"{len(self._available)} parça"
            f"{' (lazy)' if lazy else ''}"
        )

    def _load_component(self, ckey: str) -> bool:
        """Tek bir parçanın vektörlerini diskten okur."""
        if ckey in self._vectors:
            return True
        if self._dir is None or ckey not in self._available:
            return False

        cdir = self._dir / ckey
        vpath = cdir / "vectors.npy"
        if not vpath.exists():
            return False

        # mmap → dosya diskte kalır, sadece okunan sayfalar RAM'e gelir
        mode = "r" if USE_MMAP else None
        self._vectors[ckey] = np.load(str(vpath), mmap_mode=mode)

        mask_path = cdir / "valid.npy"
        self._valid_mask[ckey] = (
            np.load(str(mask_path)) if mask_path.exists()
            else np.ones(len(self._vectors[ckey]), dtype=bool)
        )
        return True

    # ── Arama ─────────────────────────────────────────────────────────────────

    def search_component(
        self,
        component_key: str,
        query_vec: np.ndarray,
        metric_fn=None,
    ) -> np.ndarray | None:
        """
        Tek bir parça için tüm ürünlere karşı benzerlik hesaplar.

        Args:
            metric_fn: metric(matrix, query) -> (n,) skorlar
                       None → cosine (vektörler zaten normalize)

        Returns:
            (n,) float array. Parçası olmayan ürünler NaN alır.
            Index'te bu parça yoksa None.
        """
        if component_key not in self._vectors:
            if not self._load_component(component_key):
                return None

        vecs = self._vectors[component_key]

        if metric_fn is not None:
            # Metrik fonksiyonları float64 bekler
            scores = metric_fn(np.asarray(vecs, dtype=np.float32), query_vec)
        else:
            # Hızlı yol — vektörler zaten normalize, tek matmul
            q = np.asarray(query_vec, dtype=np.float32)
            n = np.linalg.norm(q)
            if n > 0:
                q = q / n
            scores = np.asarray(vecs, dtype=np.float32) @ q

        mask = self._valid_mask[component_key]
        return np.where(mask, scores, np.nan)

    def search_all(
        self,
        query_vectors: dict[str, np.ndarray],
        metric_fn=None,
    ) -> dict[str, np.ndarray]:
        """Tüm parçalar için benzerlik hesaplar."""
        out: dict[str, np.ndarray] = {}
        for ckey, qvec in query_vectors.items():
            scores = self.search_component(ckey, qvec, metric_fn)
            if scores is not None:
                out[ckey] = scores
        return out

    def search_multi_metric(
        self,
        query_vectors: dict[str, np.ndarray],
        metric_fns: dict[str, callable],
    ) -> dict[str, dict[str, np.ndarray]]:
        """
        Tüm metrikleri TEK geçişte hesaplar.

        Vektör matrisi bir kez float32'ye çevrilir, tüm metrikler
        aynı diziyi kullanır — 6 metrik için 6 kat dönüşüm yapılmaz.

        Returns:
            {"cosine": {"gpu": (n,), ...}, "dot": {...}, ...}
        """
        out: dict[str, dict[str, np.ndarray]] = {m: {} for m in metric_fns}

        for ckey, qvec in query_vectors.items():
            if ckey not in self._vectors:
                if not self._load_component(ckey):
                    continue

            # Tek dönüşüm — tüm metrikler bunu kullanır
            mat = np.asarray(self._vectors[ckey], dtype=np.float32)
            mask = self._valid_mask[ckey]
            q = np.asarray(qvec, dtype=np.float32)

            for mname, mfn in metric_fns.items():
                scores = mfn(mat, q)
                out[mname][ckey] = np.where(mask, scores, np.nan)

        return out

    def unload_vectors(self) -> None:
        """Vektörleri bellekten atar, metadata kalır."""
        self._vectors.clear()
        self._valid_mask.clear()

    # ── Erişim ────────────────────────────────────────────────────────────────

    @property
    def ids(self) -> list[str]:
        return self._ids

    @property
    def meta(self) -> dict[str, dict]:
        return self._meta

    @property
    def size(self) -> int:
        return len(self._ids)

    @property
    def components(self) -> list[str]:
        return list(self._available)

    @property
    def memory_mb(self) -> float:
        """Yüklü vektörlerin bellek kullanımı."""
        return sum(
            v.nbytes for v in self._vectors.values()
            if not isinstance(v, np.memmap)
        ) / 1024 / 1024