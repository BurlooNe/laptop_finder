"""
scripts/build_component_index.py
=================================
Parça bazlı index oluşturur.

Her model için, her parça için ayrı vektör uzayı kurulur.
Ayrıca her ürünün parça metinleri metadata'ya yazılır —
hibrit modda parça bazlı Jaccard/N-gram/Numeric hesabı için gerekli.

Kullanım:
    python scripts/build_component_index.py
    python scripts/build_component_index.py --models minilm-multilingual
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from config.logger import get_logger
from config.ram_guard import current_ram_mb
from config.settings import MODELS, PATHS, EMBEDDING_BATCH_SIZE
from embedder.factory import get_embedder, all_model_keys, CUSTOM_KEY
from normalizer.components import COMPONENTS, all_component_texts
from normalizer.normalize import normalize_product
from vector_index.component_index import ComponentIndex

logger = get_logger("build_index")


def _pid(raw: dict) -> str:
    sku = (raw.get("sku") or "").strip()
    if sku:
        return f"hb_{sku}"
    url = raw.get("url", "")
    return "hb_" + hashlib.md5(url.encode()).hexdigest()[:10]


def _title_key(t: str) -> str:
    """Başlığı tekilleştirme anahtarına çevirir."""
    t = t.lower()
    t = re.sub(r"[^a-z0-9]+", "", t)
    return t[:70]


def prepare_products(raw_products: list[dict]) -> tuple[list, list[str], list[dict]]:
    """
    Ham veriyi normalize eder, metadata hazırlar.

    Filtreler:
      - Aynı SKU tekrarı
      - Aynı başlık tekrarı (farklı satıcı aynı ürün)
      - Çöp kayıtlar (kategori sayfası vb.)
    """
    normalized, ids, metas = [], [], []
    seen_ids: set[str] = set()
    seen_titles: set[str] = set()

    _JUNK = ("laptop modelleri", "laptop fiyatları", "dizüstü bilgisayar",
             "bilgisayar modelleri", "ürün bulunamadı", "sayfa bulunamadı")

    for raw in raw_products:
        pid = _pid(raw)
        if pid in seen_ids:
            continue

        title = raw.get("title", "")

        # Çöp kayıt filtresi
        if not title or len(title) < 20 or title.lower().strip() in _JUNK:
            continue
        if len(raw.get("features", {})) == 0 and len(title) < 40:
            continue

        tkey = _title_key(title)
        if tkey and tkey in seen_titles:
            continue
        seen_titles.add(tkey)
        seen_ids.add(pid)

        n = normalize_product(
            raw_features=raw.get("features", {}),
            title=title,
            url=raw.get("url", ""),
            price=raw.get("price", ""),
            price_float=raw.get("price_float"),
            list_price=raw.get("list_price", ""),
            list_price_float=raw.get("list_price_float"),
            has_discount=raw.get("has_discount", False),
            images=raw.get("images", []),
            sku=raw.get("sku", ""),
            product_id=pid,
        )
        n.product_id = pid
        normalized.append(n)
        ids.append(pid)

        # Rapor + hibrit hesabı için düz metadata
        metas.append({
            "product_id": pid,
            "title": n.title,
            "price": n.price,
            "price_float": n.price_float,
            "list_price": n.list_price,
            "list_price_float": n.list_price_float,
            "has_discount": n.has_discount,
            "url": n.url,
            "brand": n.brand,
            "model": n.model,
            "cpu": n.cpu,
            "gpu": n.gpu,
            "gpu_vram": n.gpu_vram,
            "ram": n.ram,
            "ram_type": n.ram_type,
            "storage": n.storage,
            "screen_size": n.screen_size,
            "resolution": n.resolution,
            "panel_type": n.panel_type,
            "refresh_rate": n.refresh_rate,
            "os": n.os,
            "weight": n.weight,
            "battery": n.battery,
            "color": n.color,
            # Parça bazlı hibrit hesabı için — her parçanın embedding metni
            "component_texts": all_component_texts(n),
        })

    return normalized, ids, metas


def build_all(model_keys: list[str] | None = None, progress=None) -> None:
    """Seçili modeller için parça index'lerini oluşturur."""
    say = progress or (lambda m: print(m))
    keys = model_keys or all_model_keys()

    raw_path = PATHS["raw_data"]
    if not raw_path.exists():
        raise FileNotFoundError(f"Ham veri yok: {raw_path}")

    raw_products = json.loads(raw_path.read_text("utf-8"))
    say(f"{len(raw_products)} ürün yüklendi")

    # 1. Normalize (tek sefer, tüm modeller için ortak)
    t0 = time.perf_counter()
    normalized, ids, metas = prepare_products(raw_products)
    say(f"Normalize: {len(normalized)} benzersiz ürün "
        f"({len(raw_products) - len(normalized)} tekrar/çöp elendi, "
        f"{time.perf_counter()-t0:.1f}s)")

    n_disc = sum(1 for m in metas if m.get("has_discount"))
    if n_disc:
        say(f"  {n_disc} üründe indirim tespit edildi")

    proc = PATHS["processed_data"]
    proc.parent.mkdir(parents=True, exist_ok=True)
    proc.write_text(json.dumps([n.to_dict() for n in normalized],
                               ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. Parça metinleri (tek sefer)
    comp_texts: dict[str, list[str]] = {c.key: [] for c in COMPONENTS}
    comp_valid: dict[str, list[bool]] = {c.key: [] for c in COMPONENTS}

    for n in normalized:
        texts = all_component_texts(n)
        for c in COMPONENTS:
            txt = texts.get(c.key, "")
            comp_valid[c.key].append(bool(txt))
            comp_texts[c.key].append(txt or c.label)

    say("\nParça doluluk:")
    for c in COMPONENTS:
        filled = sum(comp_valid[c.key])
        pct = filled / max(len(normalized), 1) * 100
        say(f"  {c.label:18} ×{c.weight:<4} {filled}/{len(normalized)}  ({pct:.1f}%)")

    # 3. Her model için embed + index
    for mi, mkey in enumerate(keys, 1):
        if mkey not in MODELS and mkey != CUSTOM_KEY:
            say(f"[ATLA] Bilinmeyen model: {mkey}")
            continue

        say(f"\n[{mi}/{len(keys)}] Model: {mkey}")
        t_model = time.perf_counter()

        emb = get_embedder(mkey)
        vectors_by_comp: dict[str, np.ndarray] = {}
        valid_by_comp: dict[str, np.ndarray] = {}

        for ci, c in enumerate(COMPONENTS, 1):
            texts = comp_texts[c.key]
            t0 = time.perf_counter()
            vecs = emb.encode_passages(
                texts, batch_size=EMBEDDING_BATCH_SIZE, show_progress=False
            )
            sec = time.perf_counter() - t0
            vectors_by_comp[c.key] = vecs
            valid_by_comp[c.key] = np.array(comp_valid[c.key], dtype=bool)
            say(f"    [{ci}/{len(COMPONENTS)}] {c.label:18} "
                f"{sec:6.1f}s  RAM {current_ram_mb():.0f} MB")

        emb.unload()

        idx = ComponentIndex(mkey)
        idx.build(vectors_by_comp, valid_by_comp, ids, metas)
        idx.save(PATHS["index_dir"] / mkey)

        say(f"  Tamamlandı ({time.perf_counter()-t_model:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Parça bazlı index oluşturucu")
    ap.add_argument("--models", nargs="+", default=None,
                    help=f"Modeller (varsayılan: hepsi). Mevcut: {all_model_keys()}")
    args = ap.parse_args()

    print(f"\n{'='*56}")
    print("  PARÇA BAZLI INDEX OLUŞTURUCU")
    print(f"{'='*56}\n")

    t0 = time.perf_counter()
    build_all(args.models)
    print(f"\n{'='*56}")
    print(f"  Tamamlandı ({time.perf_counter()-t0:.1f}s)")
    print(f"{'='*56}\n")


if __name__ == "__main__":
    main()