"""
scripts/01_crawl.py
====================
Hepsiburada Gaming Laptop kategorisini tarar, ham ürünleri kaydeder.

Kullanım:
    python scripts/01_crawl.py
    python scripts/01_crawl.py --limit 50
    python scripts/01_crawl.py --url "https://..." --limit 300
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.logger import get_logger
from config.settings import CRAWL, PATHS
from crawler.hepsiburada import scrape_category, scrape_product

logger = get_logger("crawl")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ürün Crawler")
    parser.add_argument("--url",   default=CRAWL["category_url"])
    parser.add_argument("--limit", type=int, default=CRAWL["product_limit"])
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    out = Path(args.output) if args.output else PATHS["raw_data"]
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*55}")
    print(f"  Hepsiburada Gaming Laptop Crawler")
    print(f"  Limit: {args.limit} ürün")
    print(f"{'='*55}\n")

    # 1. URL topla
    logger.info("Kategori sayfaları taranıyor…")
    urls = scrape_category(args.url, args.limit)
    print(f"✓ {len(urls)} ürün URL'i bulundu\n")

    # 2. Her ürünü çek
    products = []
    errors = 0
    t_start = time.perf_counter()

    for i, url in enumerate(urls, 1):
        print(f"[{i:>3}/{len(urls)}] ", end="", flush=True)
        p = scrape_product(url)
        if p:
            products.append(p.to_dict())
            print(f"✓  {p.title[:55]}")
        else:
            errors += 1
            print(f"✗  HATA — {url[:60]}")

        # Ara kayıt (her 50'de bir)
        if i % 50 == 0:
            _save(products, out)
            logger.info(f"Ara kayıt: {len(products)} ürün")

    _save(products, out)
    elapsed = time.perf_counter() - t_start

    print(f"\n{'='*55}")
    print(f"  Tamamlandı")
    print(f"  Toplam: {len(products)} ürün | Hata: {errors}")
    print(f"  Süre : {elapsed:.1f}s")
    print(f"  Çıktı: {out}")
    print(f"{'='*55}\n")


def _save(products: list, path: Path) -> None:
    path.write_text(json.dumps(products, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
