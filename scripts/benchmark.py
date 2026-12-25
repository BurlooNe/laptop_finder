"""
scripts/06_benchmark.py
========================
Performans analizi — staj görevi madde 7.

Ölçülen metrikler:
  · Embedding oluşturma süresi   (ürün başına ms)
  · Sorgu süresi                 (ortalama / p50 / p95)
  · Bellek kullanımı             (model yükleme + index)
  · Embedding boyutu             (vektör dim + disk MB)
  · Sonuç kalitesi               (self-retrieval + komşu tutarlılığı)

Çıktılar:
  data/processed/benchmark.json  — ham sonuçlar
  reports/benchmark_<ts>.html    — görsel karşılaştırma tablosu
  Terminal                       — özet tablo

Kullanım:
    python scripts/06_benchmark.py
    python scripts/06_benchmark.py --models minilm-multilingual labse
    python scripts/06_benchmark.py --queries 30 --no-html
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from config.logger import get_logger
from config.ram_guard import current_ram_mb
from config.settings import PATHS, EMBEDDING_BATCH_SIZE, VECTOR_DTYPE
from embedder.factory import get_embedder, all_model_keys, model_info
from normalizer.components import COMPONENTS, all_component_texts
from normalizer.normalize import NormalizedProduct
from similarity.metrics import SIMILARITY_METRICS, get_metric
from vector_index.component_index import ComponentIndex

logger = get_logger("benchmark")


# ─── Sonuç modeli ─────────────────────────────────────────────────────────────

@dataclass
class ModelBenchmark:
    """Tek bir modelin tüm performans ölçümleri."""
    model_key: str
    hf_name: str = ""
    dim: int = 0
    tier: str = ""

    # Embedding performansı
    embed_total_sec: float = 0.0
    embed_per_product_ms: float = 0.0
    embed_per_component_ms: dict[str, float] = field(default_factory=dict)

    # Sorgu performansı
    query_avg_ms: float = 0.0
    query_p50_ms: float = 0.0
    query_p95_ms: float = 0.0
    query_min_ms: float = 0.0
    query_max_ms: float = 0.0
    queries_per_sec: float = 0.0

    # Bellek
    load_ram_mb: float = 0.0        # model yüklendiğinde artan RAM
    index_ram_mb: float = 0.0       # index vektörlerinin belleği
    index_disk_mb: float = 0.0      # diskteki index boyutu

    # Boyut
    vector_count: int = 0           # toplam vektör sayısı
    bytes_per_vector: int = 0

    # Kalite
    self_retrieval: float = 0.0     # ürün kendini bulabiliyor mu (0-1)
    self_score_avg: float = 0.0     # kendine benzerlik ortalaması
    neighbor_overlap: float = 0.0   # diğer modellerle komşu örtüşmesi
    score_spread: float = 0.0       # skor dağılım genişliği

    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# ─── Yardımcılar ──────────────────────────────────────────────────────────────

def _load_products() -> tuple[list[NormalizedProduct], list[str]]:
    """İşlenmiş ürünleri yükler."""
    proc = PATHS["processed_data"]
    if not proc.exists():
        raise FileNotFoundError(
            f"İşlenmiş veri yok: {proc}\n"
            "Önce index oluşturun (arayüz → Modeller → Index Oluştur)."
        )

    data = json.loads(proc.read_text("utf-8"))
    prods, ids = [], []
    for d in data:
        p = NormalizedProduct(**{
            k: v for k, v in d.items()
            if k in NormalizedProduct.__dataclass_fields__
        })
        prods.append(p)
        ids.append(p.product_id)
    return prods, ids


def _dir_size_mb(path: Path) -> float:
    """Klasör boyutu (MB)."""
    if not path.exists():
        return 0.0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1024 / 1024


def _quality_check(
    ci: ComponentIndex,
    emb,
    products: list[NormalizedProduct],
    n_samples: int = 20,
) -> tuple[float, float, float]:
    """
    Sonuç kalitesini ölçer.

    Yöntem: Index'teki N ürünü sorgu olarak ver, kendini bulabiliyor mu bak.
    Sağlıklı bir model kendi kaydını #1 sırada ve ~1.0 skorla bulmalı.

    Returns:
        (self_retrieval_oranı, ortalama_self_skor, skor_yayılımı)
    """
    if not products:
        return 0.0, 0.0, 0.0

    step = max(1, len(products) // n_samples)
    samples = products[::step][:n_samples]

    hits = 0
    self_scores: list[float] = []
    all_top_scores: list[float] = []

    for prod in samples:
        texts = {k: v for k, v in all_component_texts(prod).items() if v}
        if not texts:
            continue

        keys = list(texts.keys())
        qvecs_arr = emb.encode_queries([texts[k] for k in keys])
        qvecs = {k: qvecs_arr[i] for i, k in enumerate(keys)}

        # Ağırlıklı toplam skor
        scores = ci.search_all(qvecs)
        n = ci.size
        ws = np.zeros(n)
        wt = np.zeros(n)
        weights = {c.key: c.weight for c in COMPONENTS}

        for ck, arr in scores.items():
            w = weights.get(ck, 1.0)
            ok = ~np.isnan(arr)
            ws[ok] += arr[ok] * w
            wt[ok] += w

        with np.errstate(invalid="ignore", divide="ignore"):
            overall = np.where(wt > 0, ws / wt, np.nan)

        best_idx = int(np.nanargmax(overall))
        best_score = float(overall[best_idx])
        all_top_scores.append(best_score)

        if ci.ids[best_idx] == prod.product_id:
            hits += 1
            self_scores.append(best_score)

    n_ok = len(all_top_scores) or 1
    retrieval = hits / n_ok
    avg_self = statistics.mean(self_scores) if self_scores else 0.0
    spread = (max(all_top_scores) - min(all_top_scores)) if all_top_scores else 0.0

    return retrieval, avg_self, spread


def _neighbor_sets(
    ci: ComponentIndex,
    emb,
    products: list[NormalizedProduct],
    n_samples: int = 10,
    top_k: int = 5,
) -> dict[str, set[str]]:
    """
    Her sorgu için en yakın K komşuyu döner.
    Modeller arası tutarlılık karşılaştırması için kullanılır.
    """
    step = max(1, len(products) // n_samples)
    samples = products[::step][:n_samples]
    weights = {c.key: c.weight for c in COMPONENTS}
    out: dict[str, set[str]] = {}

    for prod in samples:
        texts = {k: v for k, v in all_component_texts(prod).items() if v}
        if not texts:
            continue

        keys = list(texts.keys())
        arr = emb.encode_queries([texts[k] for k in keys])
        qvecs = {k: arr[i] for i, k in enumerate(keys)}

        scores = ci.search_all(qvecs)
        n = ci.size
        ws = np.zeros(n); wt = np.zeros(n)
        for ck, sc in scores.items():
            w = weights.get(ck, 1.0)
            ok = ~np.isnan(sc)
            ws[ok] += sc[ok] * w
            wt[ok] += w
        with np.errstate(invalid="ignore", divide="ignore"):
            overall = np.where(wt > 0, ws / wt, np.nan)

        order = np.argsort(np.nan_to_num(overall, nan=-1))[::-1]
        neigh = [ci.ids[i] for i in order[:top_k + 1]
                 if ci.ids[i] != prod.product_id][:top_k]
        out[prod.product_id] = set(neigh)

    return out


# ─── Ana benchmark ────────────────────────────────────────────────────────────

def benchmark_model(
    model_key: str,
    products: list[NormalizedProduct],
    ids: list[str],
    n_queries: int = 20,
    quality_samples: int = 20,
) -> tuple[ModelBenchmark, dict[str, set[str]]]:
    """Tek bir modeli baştan sona ölçer."""
    info = model_info(model_key)
    bm = ModelBenchmark(
        model_key=model_key,
        hf_name=info.get("hf_name", ""),
        dim=info.get("dim", 0),
        tier=info.get("tier", "?"),
    )

    index_dir = PATHS["index_dir"] / model_key
    if not (index_dir / "_meta.json").exists():
        bm.error = "index yok"
        return bm, {}

    try:
        # ── 1. Model yükleme + bellek ───────────────────────────────
        gc.collect()
        ram_before = current_ram_mb()

        emb = get_embedder(model_key)
        emb._ensure_loaded()

        bm.load_ram_mb = round(current_ram_mb() - ram_before, 1)
        bm.dim = emb.dim

        # ── 2. Embedding süresi (parça bazlı) ───────────────────────
        comp_texts: dict[str, list[str]] = {c.key: [] for c in COMPONENTS}
        for p in products:
            t = all_component_texts(p)
            for c in COMPONENTS:
                comp_texts[c.key].append(t.get(c.key, "") or c.label)

        total_embed = 0.0
        for c in COMPONENTS:
            t0 = time.perf_counter()
            emb.encode_passages(
                comp_texts[c.key],
                batch_size=EMBEDDING_BATCH_SIZE,
                show_progress=False,
            )
            sec = time.perf_counter() - t0
            total_embed += sec
            bm.embed_per_component_ms[c.key] = round(
                sec / max(len(products), 1) * 1000, 3
            )

        bm.embed_total_sec = round(total_embed, 2)
        bm.embed_per_product_ms = round(
            total_embed / max(len(products), 1) * 1000, 2
        )

        # ── 3. Index yükle + bellek/disk ────────────────────────────
        ci = ComponentIndex(model_key)
        ci.load(index_dir, lazy=False)

        bm.index_disk_mb = round(_dir_size_mb(index_dir), 2)
        bm.index_ram_mb = round(ci.memory_mb, 2)
        bm.vector_count = ci.size * len(ci.components)
        bm.bytes_per_vector = bm.dim * (2 if VECTOR_DTYPE == "float16" else 4)

        # ── 4. Sorgu süresi ─────────────────────────────────────────
        step = max(1, len(products) // n_queries)
        query_prods = products[::step][:n_queries]

        latencies: list[float] = []
        for p in query_prods:
            texts = {k: v for k, v in all_component_texts(p).items() if v}
            if not texts:
                continue
            keys = list(texts.keys())

            t0 = time.perf_counter()
            arr = emb.encode_queries([texts[k] for k in keys])
            qvecs = {k: arr[i] for i, k in enumerate(keys)}
            ci.search_all(qvecs)
            latencies.append((time.perf_counter() - t0) * 1000)

        if latencies:
            lat = np.array(latencies)
            bm.query_avg_ms = round(float(lat.mean()), 2)
            bm.query_p50_ms = round(float(np.percentile(lat, 50)), 2)
            bm.query_p95_ms = round(float(np.percentile(lat, 95)), 2)
            bm.query_min_ms = round(float(lat.min()), 2)
            bm.query_max_ms = round(float(lat.max()), 2)
            total_sec = lat.sum() / 1000
            bm.queries_per_sec = round(len(latencies) / total_sec, 1) \
                if total_sec > 0 else 0.0

        # ── 5. Kalite ───────────────────────────────────────────────
        retr, avg_self, spread = _quality_check(ci, emb, products, quality_samples)
        bm.self_retrieval = round(retr, 3)
        bm.self_score_avg = round(avg_self, 4)
        bm.score_spread = round(spread, 4)

        # Komşu kümeleri (tutarlılık karşılaştırması için)
        neighbors = _neighbor_sets(ci, emb, products, n_samples=10, top_k=5)

        emb.unload()
        ci.unload_vectors()
        gc.collect()

        return bm, neighbors

    except Exception as exc:
        bm.error = str(exc)
        logger.error(f"[{model_key}] benchmark hatası: {exc}")
        return bm, {}


def _compute_overlap(
    all_neighbors: dict[str, dict[str, set[str]]]
) -> dict[str, float]:
    """
    Modeller arası komşu örtüşmesi.

    Her model için: diğer tüm modellerle ortalama Jaccard benzerliği.
    Yüksek = model diğerleriyle aynı sonuçları buluyor (konsensüs)
    Düşük  = model farklı davranıyor (ayrıksı)
    """
    keys = list(all_neighbors.keys())
    result: dict[str, float] = {}

    for k in keys:
        others = [o for o in keys if o != k]
        if not others:
            result[k] = 0.0
            continue

        sims: list[float] = []
        for o in others:
            common_queries = set(all_neighbors[k]) & set(all_neighbors[o])
            for q in common_queries:
                a, b = all_neighbors[k][q], all_neighbors[o][q]
                if a or b:
                    sims.append(len(a & b) / len(a | b))
        result[k] = round(statistics.mean(sims), 3) if sims else 0.0

    return result


# ─── Çıktı ────────────────────────────────────────────────────────────────────

def print_table(results: list[ModelBenchmark], n_products: int) -> None:
    """Terminal özet tablosu."""
    ok = [r for r in results if not r.error]

    print(f"\n{'='*104}")
    print(f"  PERFORMANS KARŞILAŞTIRMASI — {n_products} ürün")
    print(f"{'='*104}")

    # Hız
    print(f"\n{'Model':<24} {'Boyut':>6} {'Embed':>10} {'Sorgu':>9} "
          f"{'p95':>8} {'QPS':>7}")
    print(f"{'':24} {'':6} {'ms/ürün':>10} {'ms':>9} {'ms':>8} {'':7}")
    print("-"*104)
    for r in sorted(ok, key=lambda x: x.query_avg_ms):
        print(f"{r.model_key:<24} {r.dim:>6} {r.embed_per_product_ms:>10.2f} "
              f"{r.query_avg_ms:>9.2f} {r.query_p95_ms:>8.2f} "
              f"{r.queries_per_sec:>7.1f}")

    # Bellek
    print(f"\n{'Model':<24} {'Model RAM':>11} {'Index RAM':>11} "
          f"{'Index Disk':>12} {'Vektör':>9} {'B/vektör':>10}")
    print("-"*104)
    for r in sorted(ok, key=lambda x: x.load_ram_mb):
        print(f"{r.model_key:<24} {r.load_ram_mb:>10.0f}M {r.index_ram_mb:>10.1f}M "
              f"{r.index_disk_mb:>11.1f}M {r.vector_count:>9} "
              f"{r.bytes_per_vector:>10}")

    # Kalite
    print(f"\n{'Model':<24} {'Self-Ret.':>10} {'Self Skor':>11} "
          f"{'Yayılım':>9} {'Konsensüs':>11}")
    print("-"*104)
    for r in sorted(ok, key=lambda x: -x.self_retrieval):
        print(f"{r.model_key:<24} {r.self_retrieval:>10.1%} "
              f"{r.self_score_avg:>11.4f} {r.score_spread:>9.4f} "
              f"{r.neighbor_overlap:>11.3f}")

    # Hatalar
    bad = [r for r in results if r.error]
    if bad:
        print(f"\n{'-'*104}")
        for r in bad:
            print(f"  [HATA] {r.model_key}: {r.error}")

    # Öneriler
    if ok:
        print(f"\n{'='*104}")
        print("  ÖNE ÇIKANLAR")
        print(f"{'='*104}")
        fastest_q = min(ok, key=lambda x: x.query_avg_ms)
        fastest_e = min(ok, key=lambda x: x.embed_per_product_ms)
        lightest = min(ok, key=lambda x: x.load_ram_mb)
        best_q = max(ok, key=lambda x: (x.self_retrieval, x.self_score_avg))
        consensus = max(ok, key=lambda x: x.neighbor_overlap)

        print(f"  En hızlı sorgu    : {fastest_q.model_key} "
              f"({fastest_q.query_avg_ms:.1f} ms)")
        print(f"  En hızlı embedding: {fastest_e.model_key} "
              f"({fastest_e.embed_per_product_ms:.1f} ms/ürün)")
        print(f"  En az bellek      : {lightest.model_key} "
              f"({lightest.load_ram_mb:.0f} MB)")
        print(f"  En iyi kalite     : {best_q.model_key} "
              f"(self-retrieval {best_q.self_retrieval:.0%})")
        print(f"  En tutarlı        : {consensus.model_key} "
              f"(konsensüs {consensus.neighbor_overlap:.3f})")
        print()


def write_html(results: list[ModelBenchmark], n_products: int,
               path: Path) -> None:
    """Görsel karşılaştırma raporu."""
    import datetime
    now = datetime.datetime.now().strftime("%d.%m.%Y %H:%M")
    ok = [r for r in results if not r.error]

    def bar(val: float, maxv: float, color: str) -> str:
        w = int((val / maxv * 100)) if maxv > 0 else 0
        return (f'<div class="bar-bg"><div class="bar" style="width:{w}%;'
                f'background:{color}"></div></div>')

    max_embed = max((r.embed_per_product_ms for r in ok), default=1)
    max_query = max((r.query_avg_ms for r in ok), default=1)
    max_ram = max((r.load_ram_mb for r in ok), default=1)

    rows = ""
    for r in sorted(ok, key=lambda x: -x.self_retrieval):
        rows += f"""<tr>
<td class="mk">{r.model_key}</td>
<td class="num">{r.dim}</td>
<td>{bar(r.embed_per_product_ms, max_embed, '#7c6cff')}
    <span class="v">{r.embed_per_product_ms:.1f} ms</span></td>
<td>{bar(r.query_avg_ms, max_query, '#4ade80')}
    <span class="v">{r.query_avg_ms:.1f} ms</span></td>
<td class="num">{r.query_p95_ms:.1f}</td>
<td>{bar(r.load_ram_mb, max_ram, '#facc15')}
    <span class="v">{r.load_ram_mb:.0f} MB</span></td>
<td class="num">{r.index_disk_mb:.1f} MB</td>
<td class="num" style="color:{'#4ade80' if r.self_retrieval >= .9 else '#facc15' if r.self_retrieval >= .7 else '#f87171'}">
    {r.self_retrieval:.0%}</td>
<td class="num">{r.self_score_avg:.4f}</td>
<td class="num">{r.neighbor_overlap:.3f}</td>
</tr>"""

    err_rows = "".join(
        f'<tr><td class="mk">{r.model_key}</td>'
        f'<td colspan="9" style="color:#f87171">{r.error}</td></tr>'
        for r in results if r.error
    )

    html = f"""<!DOCTYPE html><html lang="tr"><head><meta charset="UTF-8">
<title>Performans Karşılaştırması</title><style>
:root{{--bg:#0d0f16;--card:#171a24;--border:#2a2f42;--accent:#7c6cff;
--text:#e4e8f0;--muted:#6b7590}}
*{{box-sizing:border-box;margin:0;padding:0}}
body{{background:var(--bg);color:var(--text);font-family:'Segoe UI',sans-serif;
padding:24px;font-size:14px;line-height:1.6}}
h1{{color:var(--accent);font-size:1.5rem;margin-bottom:4px}}
.meta{{color:var(--muted);font-size:.83rem;margin-bottom:20px}}
.card{{background:var(--card);border:1px solid var(--border);
border-radius:14px;padding:20px;margin-bottom:18px}}
h2{{font-size:1rem;margin-bottom:14px}}
table{{width:100%;border-collapse:collapse;font-size:.82rem}}
th{{background:#1a1e2c;color:var(--muted);text-align:left;padding:9px;
font-size:.7rem;text-transform:uppercase;letter-spacing:.3px;
border-bottom:1px solid var(--border)}}
td{{padding:9px;border-bottom:1px solid #1a1e2c;vertical-align:middle}}
tr:hover td{{background:#1a1e2c}}
.mk{{font-weight:600}}
.num{{text-align:right;font-variant-numeric:tabular-nums}}
.bar-bg{{display:inline-block;width:70px;height:6px;background:#2a2f42;
border-radius:3px;vertical-align:middle;margin-right:8px;overflow:hidden}}
.bar{{height:100%;border-radius:3px}}
.v{{font-size:.75rem;font-variant-numeric:tabular-nums}}
.note{{font-size:.78rem;color:var(--muted);margin-top:14px;line-height:1.8}}
.note b{{color:var(--text)}}
</style></head><body>

<h1>Performans Karşılaştırması</h1>
<div class="meta">{now} · {n_products} ürün · {len(ok)} model</div>

<div class="card">
<h2>Model Karşılaştırması</h2>
<table><thead><tr>
<th>Model</th><th class="num">Dim</th>
<th>Embedding</th><th>Sorgu</th><th class="num">p95</th>
<th>Model RAM</th><th class="num">Index Disk</th>
<th class="num">Self-Ret.</th><th class="num">Self Skor</th>
<th class="num">Konsensüs</th>
</tr></thead><tbody>{rows}{err_rows}</tbody></table>

<div class="note">
<b>Embedding</b>: bir ürünün 7 parçasını vektöre çevirme süresi ·
<b>Sorgu</b>: sorgu embed + index arama toplam süresi ·
<b>p95</b>: sorguların %95'i bu sürenin altında ·
<b>Model RAM</b>: model belleğe yüklendiğinde artan bellek ·
<b>Self-Ret.</b>: index'teki bir ürünü sorgu olarak verince kendini
#1 sırada bulma oranı — kalite göstergesi ·
<b>Self Skor</b>: kendini bulduğundaki benzerlik skoru (1.0 ideal) ·
<b>Konsensüs</b>: diğer modellerle komşu örtüşmesi (Jaccard) —
yüksekse model diğerleriyle aynı sonuçları buluyor
</div>
</div>

<footer style="color:var(--muted);font-size:.78rem;text-align:center;
margin-top:24px">Laptop Finder · Benchmark · {now}</footer>
</body></html>"""

    path.write_text(html, encoding="utf-8")


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description="Performans analizi")
    ap.add_argument("--models", nargs="+", default=None,
                    help=f"Ölçülecek modeller. Mevcut: {all_model_keys()}")
    ap.add_argument("--queries", type=int, default=20,
                    help="Sorgu süresi ölçümü için örnek sayısı")
    ap.add_argument("--quality", type=int, default=20,
                    help="Kalite ölçümü için örnek sayısı")
    ap.add_argument("--no-html", action="store_true",
                    help="HTML rapor üretme")
    args = ap.parse_args()

    keys = args.models or all_model_keys()

    print(f"\n{'='*70}")
    print("  PERFORMANS ANALİZİ")
    print(f"{'='*70}")

    products, ids = _load_products()
    print(f"\n{len(products)} ürün · {len(keys)} model · "
          f"{args.queries} sorgu örneği\n")

    results: list[ModelBenchmark] = []
    all_neighbors: dict[str, dict[str, set[str]]] = {}

    t_start = time.perf_counter()
    for i, key in enumerate(keys, 1):
        print(f"[{i}/{len(keys)}] {key} …", end=" ", flush=True)
        t0 = time.perf_counter()
        bm, neigh = benchmark_model(
            key, products, ids, args.queries, args.quality
        )
        results.append(bm)
        if neigh:
            all_neighbors[key] = neigh

        if bm.error:
            print(f"HATA — {bm.error}")
        else:
            print(f"tamam ({time.perf_counter()-t0:.0f}s)")

    # Konsensüs skorları
    overlaps = _compute_overlap(all_neighbors)
    for r in results:
        r.neighbor_overlap = overlaps.get(r.model_key, 0.0)

    print(f"\nToplam süre: {time.perf_counter()-t_start:.0f}s")

    print_table(results, len(products))

    # JSON kaydet
    out_json = PATHS["benchmark_results"]
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({
        "n_products": len(products),
        "n_queries": args.queries,
        "vector_dtype": VECTOR_DTYPE,
        "results": [r.to_dict() for r in results],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"JSON  : {out_json}")

    # HTML kaydet
    if not args.no_html:
        import datetime
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_html = PATHS["reports_dir"] / f"benchmark_{ts}.html"
        out_html.parent.mkdir(parents=True, exist_ok=True)
        write_html(results, len(products), out_html)
        print(f"HTML  : {out_html}\n")


if __name__ == "__main__":
    main()