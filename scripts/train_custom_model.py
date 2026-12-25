"""
scripts/train_custom_model.py
==============================
Kendi Word2Vec modelini ürün verisi üzerinde eğitir.

Kullanım:
    python scripts/train_custom_model.py
    python scripts/train_custom_model.py --dim 200 --epochs 10
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import PATHS
from normalizer.components import all_component_texts
from normalizer.normalize import normalize_product
from embedder.custom_word2vec import CustomWord2Vec


def build_corpus() -> list[str]:
    """Ham veriden eğitim korpusu üretir."""
    raw_path = PATHS["raw_data"]
    if not raw_path.exists():
        raise FileNotFoundError(f"Ham veri yok: {raw_path}")

    raw = json.loads(raw_path.read_text("utf-8"))
    docs: list[str] = []

    for p in raw:
        n = normalize_product(
            raw_features=p.get("features", {}),
            title=p.get("title", ""),
            url=p.get("url", ""),
            price=p.get("price", ""),
        )
        texts = all_component_texts(n)
        full = " ".join(t for t in texts.values() if t)
        if n.title:
            full = n.title + " " + full
        if full.strip():
            docs.append(full)

        # Her parça ayrı döküman olarak da eklenir —
        # model parça içi ilişkileri daha iyi öğrenir
        for t in texts.values():
            if t and len(t.split()) > 2:
                docs.append(t)

    return docs


def main() -> None:
    ap = argparse.ArgumentParser(description="Kendi Word2Vec modelini egit")
    ap.add_argument("--dim", type=int, default=128, help="Vektor boyutu")
    ap.add_argument("--window", type=int, default=5, help="Baglam penceresi")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--negatives", type=int, default=5)
    ap.add_argument("--lr", type=float, default=0.025)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    out_dir = Path(args.output) if args.output else (
        PATHS.get("models_dir", Path("models")) / "custom_w2v"
    )

    print(f"\n{'='*60}")
    print("  KENDI EMBEDDING MODELIM - Skip-gram Egitimi")
    print(f"{'='*60}")
    print(f"  boyut={args.dim}  pencere={args.window}  "
          f"epoch={args.epochs}  negatif={args.negatives}")
    print(f"{'='*60}\n")

    docs = build_corpus()
    print(f"Korpus: {len(docs)} dokuman\n")

    t0 = time.perf_counter()
    model = CustomWord2Vec(
        dim=args.dim, window=args.window, epochs=args.epochs,
        negatives=args.negatives, lr=args.lr, min_count=args.min_count,
    )
    model.train(docs, progress=lambda m: print(m))
    elapsed = time.perf_counter() - t0

    model.save(out_dir)

    print(f"\n{'='*60}")
    print(f"  Egitim tamamlandi ({elapsed:.1f}s)")
    print(f"  Kelime sayisi : {len(model.vocab)}")
    print(f"  Vektor boyutu : {model.dim}")
    print(f"  Kayit         : {out_dir}")
    print(f"{'='*60}\n")

    # Saglik raporu
    h = model.health_check()
    print("MODEL SAGLIGI:")
    for k, v in h.items():
        print(f"  {k:18} {v}")
    print()

    # Kalite kontrolu - model gercekten ogrendi mi?
    print("KALITE KONTROL - en benzer kelimeler:\n")
    for w in ["rtx", "4060", "intel", "ryzen", "ddr5", "ssd",
              "lenovo", "144", "geforce", "nvidia"]:
        sims = model.most_similar(w, top_k=6)
        if sims:
            items = ", ".join(f"{t}({s:.2f})" for t, s in sims)
            print(f"  {w:10} -> {items}")
        else:
            print(f"  {w:10} -> (kelime dagarciginda yok)")
    print()


if __name__ == "__main__":
    main()