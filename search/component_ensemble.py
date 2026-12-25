"""
search/component_ensemble.py
=============================
Parça bazlı + çoklu model + çoklu metrik ensemble arama motoru.

Bellek stratejisi (2 GB tavan):
    Modeller ağırlığa göre iki gruba ayrılır:
      · light → birlikte bellekte tutulur (minilm, custom-w2v)
      · heavy → sırayla yüklenir, iş bitince boşaltılır
    Böylece 9 GB'lık model yığını ~2 GB'da çalışır.

Hız optimizasyonları:
    · Sorgu parçaları TEK encode çağrısında toplu işlenir (4x hızlı)
    · Tüm metrikler tek matris dönüşümüyle hesaplanır (6x az dönüşüm)
    · Index vektörleri float16 + mmap (bellek yarıya iner)

Hesaplama zinciri:
  1. Sorgu ürünü kazınır, parçalara ayrılır
  2. Her MODEL için: her PARÇA × her METRİK → parça_skoru
     model_skoru = Σ(parça_skoru × ağırlık) ÷ Σ(ağırlık)
  3. embedding_skoru = tüm model skorlarının ortalaması
  4. (hibrit) her parça için Jaccard/N-gram/Numeric → final skor
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field

import numpy as np

from config.logger import get_logger
from config.ram_guard import check as ram_check, current_ram_mb
from config.settings import (
    MODELS, SEARCH, PATHS, MODEL_MEMORY_BUDGET,
    CUSTOM_MODEL_RAM_MB, CUSTOM_MODEL_TIER,
)
from crawler.hepsiburada import scrape_product
from embedder.factory import get_embedder, CUSTOM_KEY, all_model_keys
from normalizer.components import COMPONENTS, all_component_texts
from normalizer.normalize import normalize_product, NormalizedProduct
from similarity.metrics import get_metric, SIMILARITY_METRICS
from similarity.custom import (
    jaccard_similarity, ngram_similarity, numeric_similarity,
)
from vector_index.component_index import ComponentIndex

logger = get_logger(__name__)


# ─── Sonuç modelleri ──────────────────────────────────────────────────────────

@dataclass
class ProductResult:
    """Tek bir ürünün tüm skorları."""
    rank: int
    product_id: str
    overall_score: float
    model_scores: dict[str, float]
    component_scores: dict[str, dict[str, float]]
    component_avg: dict[str, float]
    std_dev: float
    metadata: dict = field(default_factory=dict)
    metric_breakdown: dict[str, float] = field(default_factory=dict)
    hybrid_parts: dict[str, float] = field(default_factory=dict)
    embedding_score: float = 0.0
    component_hybrid: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "product_id": self.product_id,
            "overall_score": round(self.overall_score, 4),
            "std_dev": round(self.std_dev, 4),
            "embedding_score": round(self.embedding_score, 4),
            "model_scores": {k: round(v, 4) for k, v in self.model_scores.items()},
            "component_avg": {k: round(v, 4) for k, v in self.component_avg.items()},
            "component_scores": {
                c: {m: round(s, 4) for m, s in ms.items()}
                for c, ms in self.component_scores.items()
            },
            "component_hybrid": {
                c: {k: round(v, 4) for k, v in d.items()}
                for c, d in self.component_hybrid.items()
            },
            "metric_breakdown": {k: round(v, 4)
                                 for k, v in self.metric_breakdown.items()},
            "hybrid_parts": {k: round(v, 4)
                             for k, v in self.hybrid_parts.items()
                             if isinstance(v, (int, float))},
            "metadata": self.metadata,
        }


@dataclass
class SearchReport:
    """Tam arama çıktısı."""
    query_url: str
    query_product: NormalizedProduct | None
    query_components: dict[str, str]
    results: list[ProductResult]
    total_found: int
    total_indexed: int
    elapsed_ms: float
    models_used: list[str]
    components_used: list[str]
    component_weights: dict[str, float]
    timings: dict[str, float] = field(default_factory=dict)
    per_model_timings: dict[str, float] = field(default_factory=dict)
    metrics_used: list[str] = field(default_factory=lambda: ["cosine"])
    hybrid_enabled: bool = False
    hybrid_weights: dict[str, float] = field(default_factory=dict)
    peak_ram_mb: float = 0.0
    memory_strategy: str = ""


# ─── Motor ────────────────────────────────────────────────────────────────────

class ComponentEnsembleEngine:
    """Parça bazlı çoklu model + çoklu metrik arama motoru."""

    def __init__(
        self,
        model_keys: list[str] | None = None,
        component_weights: dict[str, float] | None = None,
        metrics: list[str] | None = None,
        use_hybrid: bool = False,
        hybrid_weights: dict[str, float] | None = None,
        memory_budget: int | None = None,
        progress_cb=None,
    ) -> None:
        """
        Args:
            model_keys:        Kullanılacak modeller (None → hepsi + custom)
            component_weights: Parça ağırlıkları
            metrics:           ["cosine", "dot", ...] — ortalaması alınır
            use_hybrid:        Embedding + Jaccard + n-gram + numeric karışımı
            hybrid_weights:    {"embedding": .55, "jaccard": .15, ...}
            memory_budget:     Aynı anda bellekte tutulacak model bütçesi (byte)
        """
        self._model_keys = model_keys or all_model_keys()
        self._weights = component_weights or {c.key: c.weight for c in COMPONENTS}
        self._metric_names = metrics or ["cosine"]
        self._metric_fns = {m: get_metric(m) for m in self._metric_names}
        self._use_hybrid = use_hybrid
        self._hybrid_w = hybrid_weights or {
            "embedding": 0.55, "jaccard": 0.15,
            "ngram": 0.15, "numeric": 0.15,
        }
        self._budget = memory_budget or MODEL_MEMORY_BUDGET

        # light modeller sürekli bellekte, heavy'ler sırayla
        self._light_embedders: dict = {}
        self._indexes: dict[str, ComponentIndex] = {}
        self._light_keys: list[str] = []
        self._heavy_keys: list[str] = []

        self._ready = False
        self._progress = progress_cb or (lambda msg: None)
        self._load_problems: list[tuple[str, str]] = []
        self._peak_ram = 0.0

    # ── Ayar değiştirme ───────────────────────────────────────────────────────

    def set_metrics(self, metrics: list[str]) -> None:
        self._metric_names = list(metrics)
        self._metric_fns = {m: get_metric(m) for m in metrics}
        logger.info(f"Metrikler: {', '.join(metrics)}")

    def set_metric(self, metric: str) -> None:
        self.set_metrics([metric])

    def set_weights(self, weights: dict[str, float]) -> None:
        self._weights = dict(weights)

    def set_hybrid_weights(self, weights: dict[str, float]) -> None:
        self._hybrid_w = dict(weights)

    # ── Model ağırlık sınıflandırması ─────────────────────────────────────────

    @staticmethod
    def _model_ram_mb(key: str) -> int:
        if key == CUSTOM_KEY:
            return CUSTOM_MODEL_RAM_MB
        return MODELS.get(key, {}).get("approx_ram_mb", 1000)

    @staticmethod
    def _model_tier(key: str) -> str:
        if key == CUSTOM_KEY:
            return CUSTOM_MODEL_TIER
        return MODELS.get(key, {}).get("tier", "heavy")

    def _plan_memory(self, keys: list[str]) -> tuple[list[str], list[str]]:
        """
        Modelleri bütçeye göre iki gruba ayırır.

        Returns:
            (light_keys, heavy_keys)
              light → hepsi birlikte bellekte kalır
              heavy → sırayla yüklenip boşaltılır
        """
        light, heavy = [], []
        used = 0

        # Önce tier="light" olanlar, küçükten büyüğe
        candidates = sorted(
            [k for k in keys if self._model_tier(k) == "light"],
            key=self._model_ram_mb,
        )
        for k in candidates:
            mb = self._model_ram_mb(k)
            if used + mb * 1024 * 1024 <= self._budget:
                light.append(k)
                used += mb * 1024 * 1024
            else:
                heavy.append(k)

        # Kalan bütçeye sığan bir heavy model de light'a alınabilir
        rest = sorted(
            [k for k in keys if self._model_tier(k) != "light"],
            key=self._model_ram_mb,
        )
        for k in rest:
            mb = self._model_ram_mb(k)
            if used + mb * 1024 * 1024 <= self._budget:
                light.append(k)
                used += mb * 1024 * 1024
            else:
                heavy.append(k)

        # Orijinal sırayı koru
        light = [k for k in keys if k in light]
        heavy = [k for k in keys if k in heavy]
        return light, heavy

    # ── Yükleme ───────────────────────────────────────────────────────────────

    def load(self) -> None:
        """
        Index'leri yükler, modelleri bellek planına göre hazırlar.

        Light modeller hemen yüklenir. Heavy modeller arama sırasında
        sırayla yüklenip boşaltılır.
        """
        t_start = time.perf_counter()
        valid: list[str] = []
        problems: list[tuple[str, str]] = []

        # 1. Index'leri kontrol et ve yükle (lazy — vektörler mmap)
        for key in self._model_keys:
            index_dir = PATHS["index_dir"] / key

            if not (index_dir / "_meta.json").exists():
                problems.append((key, "index oluşturulmamış"))
                continue

            try:
                ci = ComponentIndex(key)
                ci.load(index_dir, lazy=True)
                self._indexes[key] = ci
                valid.append(key)
            except Exception as exc:
                problems.append((key, f"index okunamadı — {exc}"))

        self._load_problems = problems

        if problems:
            lines = [f"  · {k}: {p}" for k, p in problems]
            msg = (f"{len(problems)} model kullanılamıyor:\n" + "\n".join(lines) +
                   "\n\nÇözüm: Modeller sekmesinden bu modelleri seçip "
                   "'Index Oluştur' deyin.")
            if not valid:
                raise RuntimeError(msg)
            logger.error(msg)
            self._progress(msg)

        if not valid:
            raise RuntimeError(
                "Hiçbir index bulunamadı. Modeller sekmesinden index oluşturun."
            )

        # 2. Bellek planı
        self._model_keys = valid
        self._light_keys, self._heavy_keys = self._plan_memory(valid)

        budget_mb = self._budget / 1024 / 1024
        light_mb = sum(self._model_ram_mb(k) for k in self._light_keys)
        self._progress(
            f"Bellek planı: {len(self._light_keys)} model kalıcı "
            f"(~{light_mb} MB), {len(self._heavy_keys)} model sırayla"
        )
        logger.info(
            f"Bütçe {budget_mb:.0f} MB · "
            f"kalıcı: {self._light_keys} · sıralı: {self._heavy_keys}"
        )

        # 3. Light modelleri şimdi yükle
        for key in self._light_keys:
            try:
                self._progress(f"Yükleniyor (kalıcı): {key}")
                emb = get_embedder(key)
                emb._ensure_loaded()

                if not self._check_dim(key, emb):
                    emb.unload()
                    continue

                self._light_embedders[key] = emb
                ram_check()
                self._peak_ram = max(self._peak_ram, current_ram_mb())
            except Exception as exc:
                logger.error(f"[{key}] yüklenemedi: {exc}")
                self._load_problems.append((key, str(exc)))

        self._ready = True
        total = (time.perf_counter() - t_start) * 1000
        logger.info(
            f"Motor hazır: {len(valid)} model ({total:.0f}ms, "
            f"RAM {current_ram_mb():.0f} MB)"
        )

    def _check_dim(self, key: str, emb) -> bool:
        """Model boyutu index'le uyumlu mu?"""
        ci = self._indexes.get(key)
        if ci is None:
            return False
        for ckey in ci.components:
            if ci._load_component(ckey):
                idx_dim = int(ci._vectors[ckey].shape[1])
                if idx_dim != emb.dim:
                    msg = (f"BOYUT UYUŞMAZLIĞI — model {emb.dim}d, "
                           f"index {idx_dim}d")
                    logger.error(f"[{key}] {msg}")
                    self._load_problems.append((key, msg))
                    return False
                break
        return True

    @property
    def load_problems(self) -> list[tuple[str, str]]:
        return self._load_problems

    @property
    def models(self) -> list[str]:
        return self._model_keys

    # ── Arama ─────────────────────────────────────────────────────────────────

    def search(self, url: str, top_k: int | None = None) -> SearchReport:
        """Verilen ürün URL'ine en benzer ürünleri bulur."""
        if not self._ready:
            raise RuntimeError("load() çağrılmadı.")

        k = top_k or SEARCH["top_k"]
        timings: dict[str, float] = {}
        per_model: dict[str, float] = {}
        t_total = time.perf_counter()

        strategy = (f"{len(self._light_keys)} kalıcı + "
                    f"{len(self._heavy_keys)} sıralı")

        # 1. Kazı
        self._progress("Ürün sayfası kazınıyor…")
        t0 = time.perf_counter()
        raw = scrape_product(url)
        timings["scrape_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        if raw is None:
            logger.error(f"Kazınamadı: {url}")
            return SearchReport(
                query_url=url, query_product=None, query_components={},
                results=[], total_found=0, total_indexed=0, elapsed_ms=0,
                models_used=self._model_keys, components_used=[],
                component_weights=self._weights, timings=timings,
                metrics_used=self._metric_names,
                hybrid_enabled=self._use_hybrid,
                hybrid_weights=self._hybrid_w if self._use_hybrid else {},
                memory_strategy=strategy,
            )

        self._progress(f"Kazındı: {raw.title[:45]}")

        # 2. Normalize + parçalara ayır
        t0 = time.perf_counter()
        norm = normalize_product(
            raw_features=raw.features, title=raw.title, url=raw.url,
            price=raw.price, price_float=raw.price_float,
            list_price=getattr(raw, "list_price", ""),
            list_price_float=getattr(raw, "list_price_float", None),
            has_discount=getattr(raw, "has_discount", False),
            images=raw.images, sku=raw.sku,
        )
        comp_texts = all_component_texts(norm)
        active_comps = {ck: txt for ck, txt in comp_texts.items() if txt}
        timings["normalize_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        logger.info(f"Aktif parçalar: {list(active_comps.keys())}")
        self._progress(f"{len(active_comps)} parça çıkarıldı")

        comp_keys = list(active_comps.keys())
        comp_vals = list(active_comps.values())

        # 3. Model bazlı skorlar
        score_cube: dict[str, dict[str, np.ndarray]] = {}
        metric_cube: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        ref_ids: list[str] = []
        ref_meta: dict[str, dict] = {}
        embed_total = search_total = 0.0

        order = self._light_keys + self._heavy_keys
        for mi, mkey in enumerate(order, 1):
            if mkey not in self._indexes:
                continue

            ci = self._indexes[mkey]
            if not ref_ids:
                ref_ids = ci.ids
                ref_meta = ci.meta

            is_light = mkey in self._light_embedders
            self._progress(
                f"Model {mi}/{len(order)}: {mkey}"
                f"{'' if is_light else ' (yükleniyor…)'}"
            )

            # Modeli al — light ise hazır, heavy ise şimdi yükle
            t0 = time.perf_counter()
            if is_light:
                emb = self._light_embedders[mkey]
            else:
                try:
                    emb = get_embedder(mkey)
                    emb._ensure_loaded()
                except Exception as exc:
                    logger.error(f"[{mkey}] yüklenemedi: {exc}")
                    continue

            # Tüm parçaları TEK çağrıda encode et (4x hızlı)
            qvec_arr = emb.encode_queries(comp_vals)
            qvecs = {ck: qvec_arr[i] for i, ck in enumerate(comp_keys)}
            e_ms = (time.perf_counter() - t0) * 1000
            embed_total += e_ms

            # Tüm metrikleri TEK matris dönüşümüyle hesapla
            t0 = time.perf_counter()
            per_metric = ci.search_multi_metric(qvecs, self._metric_fns)

            merged: dict[str, np.ndarray] = {}
            for ckey in qvecs:
                stack = [pm[ckey] for pm in per_metric.values() if ckey in pm]
                if stack:
                    with np.errstate(invalid="ignore"):
                        merged[ckey] = np.nanmean(np.vstack(stack), axis=0)

            score_cube[mkey] = merged
            metric_cube[mkey] = per_metric

            s_ms = (time.perf_counter() - t0) * 1000
            search_total += s_ms
            per_model[mkey] = round(e_ms + s_ms, 1)

            self._peak_ram = max(self._peak_ram, current_ram_mb())

            # Heavy model → hemen boşalt
            if not is_light:
                emb.unload()
                del emb
                gc.collect()
                logger.debug(f"[{mkey}] boşaltıldı, RAM {current_ram_mb():.0f} MB")

            ram_check()

        timings["embed_ms"] = round(embed_total, 1)
        timings["search_ms"] = round(search_total, 1)

        # 4. Birleştir
        self._progress("Skorlar birleştiriliyor…")
        t0 = time.perf_counter()
        results = self._combine(
            score_cube, metric_cube, ref_ids, ref_meta, url, k,
            query_components=active_comps,
        )
        timings["merge_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        total_ms = round((time.perf_counter() - t_total) * 1000, 1)
        timings["total_ms"] = total_ms

        used_comps = sorted({c for m in score_cube.values() for c in m})
        logger.info(
            f"Arama bitti: {len(results)} sonuç, {total_ms:.0f}ms, "
            f"tepe RAM {self._peak_ram:.0f} MB"
        )

        return SearchReport(
            query_url=url,
            query_product=norm,
            query_components=active_comps,
            results=results,
            total_found=len(results),
            total_indexed=len(ref_ids),
            elapsed_ms=total_ms,
            models_used=[k for k in order if k in score_cube],
            components_used=used_comps,
            component_weights={c: self._weights.get(c, 1.0) for c in used_comps},
            timings=timings,
            per_model_timings=per_model,
            metrics_used=self._metric_names,
            hybrid_enabled=self._use_hybrid,
            hybrid_weights=self._hybrid_w if self._use_hybrid else {},
            peak_ram_mb=round(self._peak_ram, 1),
            memory_strategy=strategy,
        )

    # ── Skor birleştirme ──────────────────────────────────────────────────────

    def _combine(
        self,
        score_cube: dict[str, dict[str, np.ndarray]],
        metric_cube: dict[str, dict[str, dict[str, np.ndarray]]],
        ids: list[str],
        meta: dict[str, dict],
        query_url: str,
        top_k: int,
        query_components: dict[str, str] | None = None,
    ) -> list[ProductResult]:
        """Parça skorlarını model skorlarına, onları genel skora çevirir."""
        n = len(ids)
        model_keys = list(score_cube.keys())

        model_matrix = np.full((n, len(model_keys)), np.nan, dtype=np.float64)
        comp_matrix: dict[str, np.ndarray] = {}

        for mi, mkey in enumerate(model_keys):
            comps = score_cube[mkey]
            if not comps:
                continue

            weighted_sum = np.zeros(n, dtype=np.float64)
            weight_sum = np.zeros(n, dtype=np.float64)

            for ckey, scores in comps.items():
                w = self._weights.get(ckey, 1.0)
                valid = ~np.isnan(scores)
                weighted_sum[valid] += scores[valid] * w
                weight_sum[valid] += w

                if ckey not in comp_matrix:
                    comp_matrix[ckey] = np.full((n, len(model_keys)), np.nan)
                comp_matrix[ckey][:, mi] = scores

            with np.errstate(invalid="ignore", divide="ignore"):
                model_matrix[:, mi] = np.where(
                    weight_sum > 0, weighted_sum / weight_sum, np.nan
                )

        # Metrik bazında genel skor
        metric_overall: dict[str, np.ndarray] = {}
        for mname in self._metric_names:
            acc = np.full((n, len(model_keys)), np.nan)
            for mi, mkey in enumerate(model_keys):
                pm = metric_cube.get(mkey, {}).get(mname, {})
                if not pm:
                    continue
                ws = np.zeros(n); wt = np.zeros(n)
                for ckey, sc in pm.items():
                    w = self._weights.get(ckey, 1.0)
                    ok = ~np.isnan(sc)
                    ws[ok] += sc[ok] * w
                    wt[ok] += w
                with np.errstate(invalid="ignore", divide="ignore"):
                    acc[:, mi] = np.where(wt > 0, ws / wt, np.nan)
            with np.errstate(invalid="ignore"):
                metric_overall[mname] = np.nanmean(acc, axis=1)

        with np.errstate(invalid="ignore"):
            overall = np.nanmean(model_matrix, axis=1)
            stds = np.nanstd(model_matrix, axis=1)

        order = np.argsort(np.nan_to_num(overall, nan=-1.0))[::-1]
        scan_limit = n if self._use_hybrid else top_k

        w_emb = self._hybrid_w.get("embedding", 0.55)
        w_j   = self._hybrid_w.get("jaccard", 0.15)
        w_n   = self._hybrid_w.get("ngram", 0.15)
        w_num = self._hybrid_w.get("numeric", 0.15)

        results: list[ProductResult] = []
        for idx in order:
            pid = ids[idx]
            m = meta.get(pid, {})
            if m.get("url", "") == query_url:
                continue
            if np.isnan(overall[idx]):
                continue

            model_scores = {
                mk: float(model_matrix[idx, mi])
                for mi, mk in enumerate(model_keys)
                if not np.isnan(model_matrix[idx, mi])
            }

            comp_scores: dict[str, dict[str, float]] = {}
            comp_avg: dict[str, float] = {}
            for ckey, mat in comp_matrix.items():
                row = mat[idx]
                per = {
                    mk: float(row[mi])
                    for mi, mk in enumerate(model_keys)
                    if not np.isnan(row[mi])
                }
                if per:
                    comp_scores[ckey] = per
                    comp_avg[ckey] = float(np.nanmean(row))

            metric_bd = {
                mn: float(arr[idx])
                for mn, arr in metric_overall.items()
                if not np.isnan(arr[idx])
            }

            emb_score = float(overall[idx])
            final_score = emb_score
            hybrid_parts: dict[str, float] = {}
            comp_hybrid: dict[str, dict[str, float]] = {}

            # ── Hibrit mod — PARÇA BAZLI ─────────────────────────────
            if self._use_hybrid and query_components:
                cand_texts = m.get("component_texts", {}) or {}

                agg_j: list[tuple[float, float]] = []
                agg_n: list[tuple[float, float]] = []
                agg_num: list[tuple[float, float]] = []

                for ckey, q_txt in query_components.items():
                    c_txt = cand_texts.get(ckey, "")
                    if not c_txt:
                        continue

                    cw = self._weights.get(ckey, 1.0)
                    j = jaccard_similarity(q_txt, c_txt)
                    ng = ngram_similarity(q_txt, c_txt, n=3)
                    nm = numeric_similarity(q_txt, c_txt)

                    entry: dict[str, float] = {"jaccard": j, "ngram": ng}
                    agg_j.append((j, cw))
                    agg_n.append((ng, cw))
                    if nm is not None:
                        entry["numeric"] = nm
                        agg_num.append((nm, cw))
                    if ckey in comp_avg:
                        entry["embedding"] = comp_avg[ckey]

                    comp_hybrid[ckey] = entry

                def _wavg(pairs: list[tuple[float, float]]) -> float | None:
                    if not pairs:
                        return None
                    tot = sum(w for _, w in pairs)
                    return sum(s * w for s, w in pairs) / tot if tot else None

                J = _wavg(agg_j)
                N = _wavg(agg_n)
                NUM = _wavg(agg_num)

                if J is None or N is None:
                    q_all = " ".join(query_components.values())
                    p_all = " ".join(
                        str(m.get(f, "")) for f in
                        ("title", "gpu", "gpu_vram", "cpu", "ram", "ram_type",
                         "storage", "screen_size", "resolution", "os")
                        if m.get(f)
                    )
                    if J is None:
                        J = jaccard_similarity(q_all, p_all)
                    if N is None:
                        N = ngram_similarity(q_all, p_all, n=3)
                    if NUM is None:
                        NUM = numeric_similarity(q_all, p_all)

                hybrid_parts = {"embedding": emb_score,
                                "jaccard": J, "ngram": N}
                num_w = num_term = 0.0
                if NUM is not None:
                    hybrid_parts["numeric"] = NUM
                    num_w = w_num
                    num_term = NUM * w_num

                total_w = w_emb + w_j + w_n + num_w
                final_score = (
                    (emb_score * w_emb + J * w_j + N * w_n + num_term) / total_w
                    if total_w else emb_score
                )

            results.append(ProductResult(
                rank=len(results) + 1,
                product_id=pid,
                overall_score=final_score,
                embedding_score=emb_score,
                metric_breakdown=metric_bd,
                hybrid_parts=hybrid_parts,
                component_hybrid=comp_hybrid,
                model_scores=model_scores,
                component_scores=comp_scores,
                component_avg=comp_avg,
                std_dev=float(stds[idx]) if not np.isnan(stds[idx]) else 0.0,
                metadata=m,
            ))

            if len(results) >= scan_limit:
                break

        if self._use_hybrid:
            results.sort(key=lambda r: r.overall_score, reverse=True)
            results = results[:top_k]
            for i, r in enumerate(results, 1):
                r.rank = i

        return results

    # ── Temizlik ──────────────────────────────────────────────────────────────

    def unload_all(self) -> None:
        """Tüm modelleri ve vektörleri bellekten atar."""
        for emb in self._light_embedders.values():
            emb.unload()
        self._light_embedders.clear()
        for ci in self._indexes.values():
            ci.unload_vectors()
        gc.collect()
        logger.info(f"Tüm bellek boşaltıldı — RAM {current_ram_mb():.0f} MB")