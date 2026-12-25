"""
tests/test_index.py
====================
ComponentIndex testleri.

Not: Bu dosya eskiden `vector_index.index` içindeki NumpyIndex / FAISSIndex /
SearchResult sınıflarını test ediyordu. O modül `ComponentIndex`'e
dönüştürüldüğünde test güncellenmemişti ve import hatası veriyordu.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest

from vector_index.component_index import ComponentIndex


DIM, N = 64, 30
COMPONENTS = ["gpu", "cpu", "ram"]
MODEL_KEY = "test-model"


# ─── Yardımcılar ──────────────────────────────────────────────────────────────

def _vecs(n=N, dim=DIM, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, dim)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v


def _ids(n=N):
    return [f"p_{i}" for i in range(n)]


def _meta(n=N):
    return [{"title": f"T{i}", "url": f"http://x/{i}"} for i in range(n)]


def _built(n=N, missing=None):
    """
    Dolu bir ComponentIndex döndürür.

    missing: {"gpu": [3, 7]} → o parçada bu satırlar 'yok' işaretlenir
    """
    missing = missing or {}
    vectors, valid = {}, {}
    for i, ckey in enumerate(COMPONENTS):
        vectors[ckey] = _vecs(n, seed=i)
        m = np.ones(n, dtype=bool)
        for row in missing.get(ckey, []):
            m[row] = False
        valid[ckey] = m

    ci = ComponentIndex(MODEL_KEY)
    ci.build(vectors, valid, _ids(n), _meta(n))
    return ci


# ─── Oluşturma ────────────────────────────────────────────────────────────────

class TestBuild:
    def test_size_and_ids(self):
        ci = _built()
        assert ci.size == N
        assert ci.ids == _ids()

    def test_components_registered(self):
        ci = _built()
        assert sorted(ci.components) == sorted(COMPONENTS)

    def test_metadata_lookup(self):
        ci = _built()
        assert ci.meta["p_5"]["title"] == "T5"

    def test_vectors_are_normalized(self):
        """build() L2 normalize etmeli — cosine'in tek matmul'e inmesi buna bağlı."""
        ci = _built()
        scores = ci.search_component("gpu", _vecs(1, seed=0)[0])
        # Normalize edilmiş vektörlerde cosine skoru [-1, 1] aralığında kalır
        assert np.nanmax(np.abs(scores)) <= 1.0 + 1e-2

    def test_empty_component_skipped(self):
        ci = ComponentIndex(MODEL_KEY)
        ci.build(
            {"gpu": _vecs(), "cpu": np.empty((0, DIM), dtype=np.float32)},
            {"gpu": np.ones(N, dtype=bool)},
            _ids(), _meta(),
        )
        assert "cpu" not in ci.components
        assert "gpu" in ci.components


# ─── Arama ────────────────────────────────────────────────────────────────────

class TestSearch:
    def test_shape(self):
        ci = _built()
        scores = ci.search_component("gpu", _vecs(1, seed=0)[0])
        assert scores is not None
        assert scores.shape == (N,)

    def test_self_similarity_is_highest(self):
        """Bir ürünün kendi vektörüyle sorgulanması en yüksek skoru vermeli."""
        ci = _built()
        vecs = _vecs(seed=0)
        scores = ci.search_component("gpu", vecs[7])
        assert int(np.nanargmax(scores)) == 7
        assert scores[7] == pytest.approx(1.0, abs=1e-2)

    def test_missing_component_is_nan(self):
        """valid=False olan ürünler NaN almalı — sıralamaya karışmamalı."""
        ci = _built(missing={"gpu": [3, 11]})
        scores = ci.search_component("gpu", _vecs(1, seed=0)[0])
        assert np.isnan(scores[3])
        assert np.isnan(scores[11])
        assert not np.isnan(scores[0])

    def test_unknown_component_returns_none(self):
        ci = _built()
        assert ci.search_component("yok_boyle_parca", _vecs(1)[0]) is None

    def test_search_all(self):
        ci = _built()
        q = {c: _vecs(1, seed=i)[0] for i, c in enumerate(COMPONENTS)}
        out = ci.search_all(q)
        assert sorted(out.keys()) == sorted(COMPONENTS)
        assert all(v.shape == (N,) for v in out.values())

    def test_search_all_skips_unknown(self):
        ci = _built()
        out = ci.search_all({"gpu": _vecs(1)[0], "yok": _vecs(1)[0]})
        assert "gpu" in out and "yok" not in out

    def test_custom_metric_fn_is_used(self):
        """metric_fn verilirse ComponentIndex onu çağırmalı, cosine'e düşmemeli."""
        ci = _built()
        calls = []

        def fake_metric(matrix, query):
            calls.append(matrix.shape)
            return np.full(len(matrix), 0.42, dtype=np.float32)

        scores = ci.search_component("gpu", _vecs(1)[0], metric_fn=fake_metric)
        assert calls, "metric_fn hiç çağrılmadı"
        assert np.allclose(scores, 0.42)


class TestMultiMetric:
    def test_all_metrics_present(self):
        ci = _built()
        metrics = {
            "cosine": lambda m, q: m @ q,
            "dot": lambda m, q: m @ q * 2.0,
        }
        q = {c: _vecs(1, seed=i)[0] for i, c in enumerate(COMPONENTS)}
        out = ci.search_multi_metric(q, metrics)

        assert sorted(out.keys()) == ["cosine", "dot"]
        for mname in out:
            assert sorted(out[mname].keys()) == sorted(COMPONENTS)

    def test_matches_single_metric_path(self):
        """Tek geçişli hesap, tek tek hesapla aynı sonucu vermeli."""
        ci = _built()
        metric = lambda m, q: m @ q
        qv = _vecs(1, seed=0)[0]

        single = ci.search_component("gpu", qv, metric_fn=metric)
        multi = ci.search_multi_metric({"gpu": qv}, {"m": metric})["m"]["gpu"]

        np.testing.assert_allclose(single, multi, rtol=1e-5)

    def test_mask_applied(self):
        ci = _built(missing={"cpu": [2]})
        out = ci.search_multi_metric(
            {"cpu": _vecs(1, seed=1)[0]}, {"m": lambda m, q: m @ q}
        )
        assert np.isnan(out["m"]["cpu"][2])


# ─── Kayıt / Yükleme ──────────────────────────────────────────────────────────

class TestSaveLoad:
    def test_roundtrip(self):
        ci = _built()
        with tempfile.TemporaryDirectory() as d:
            ci.save(d)

            ci2 = ComponentIndex(MODEL_KEY)
            ci2.load(d)

            assert ci2.size == N
            assert ci2.ids == ci.ids
            assert sorted(ci2.components) == sorted(COMPONENTS)
            assert ci2.meta["p_5"]["title"] == "T5"

    def test_scores_survive_roundtrip(self):
        ci = _built()
        qv = _vecs(1, seed=0)[0]
        before = ci.search_component("gpu", qv)

        with tempfile.TemporaryDirectory() as d:
            ci.save(d)
            ci2 = ComponentIndex(MODEL_KEY)
            ci2.load(d)
            after = ci2.search_component("gpu", qv)

        # float16 depolama nedeniyle küçük sapma normal
        np.testing.assert_allclose(before, after, atol=1e-2)

    def test_valid_mask_survives_roundtrip(self):
        ci = _built(missing={"gpu": [4]})
        with tempfile.TemporaryDirectory() as d:
            ci.save(d)
            ci2 = ComponentIndex(MODEL_KEY)
            ci2.load(d)
            scores = ci2.search_component("gpu", _vecs(1, seed=0)[0])
        assert np.isnan(scores[4])

    def test_lazy_load_defers_vectors(self):
        """lazy=True → load() sırasında vektörler belleğe alınmamalı."""
        ci = _built()
        with tempfile.TemporaryDirectory() as d:
            ci.save(d)
            ci2 = ComponentIndex(MODEL_KEY)
            ci2.load(d, lazy=True)
            assert ci2.memory_mb == 0.0
            ci2.search_component("gpu", _vecs(1)[0])   # ilk kullanım → yükler
            assert ci2.size == N

    def test_missing_meta_raises(self):
        with tempfile.TemporaryDirectory() as d:
            with pytest.raises(FileNotFoundError):
                ComponentIndex(MODEL_KEY).load(d)


class TestUnload:
    def test_unload_keeps_metadata(self):
        ci = _built()
        ci.search_component("gpu", _vecs(1)[0])
        ci.unload_vectors()

        assert ci.size == N                 # metadata duruyor
        assert ci.meta["p_0"]["title"] == "T0"
        assert ci.memory_mb == 0.0
