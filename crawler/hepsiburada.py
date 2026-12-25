"""
crawler/hepsiburada.py
=======================
Hepsiburada Playwright crawler.

Fiyat mantığı:
    data-test-id='price'         → satış fiyatı (indirimliyse indirimli)
    data-test-id='prev-price'    → liste fiyatı (üstü çizili)
    price-current-price          → GÜVENİLMEZ, en sona bırakılır
"""
from __future__ import annotations
import json, re, time
from dataclasses import dataclass, field, asdict
from typing import Any
from config.logger import get_logger
from config.settings import CRAWL

logger = get_logger(__name__)
_PRICE_RE = re.compile(r"[\d.,]+")


# ─── Veri Modeli ──────────────────────────────────────────────────────────────

@dataclass
class Product:
    url: str
    title: str = ""
    price: str = ""                      # satış fiyatı (indirimliyse indirimli)
    price_float: float | None = None
    list_price: str = ""                 # liste fiyatı (indirim öncesi)
    list_price_float: float | None = None
    has_discount: bool = False
    features: dict[str, str] = field(default_factory=dict)
    images: list[str] = field(default_factory=list)
    sku: str = ""
    category: str = "gaming-laptop"
    site: str = "hepsiburada"

    def to_dict(self) -> dict:
        return asdict(self)


# ─── Fiyat çıkarma ────────────────────────────────────────────────────────────

_PRICE_NOISE = re.compile(
    r"sepete\s*özel|sepette|kazanc|kazanç|indirim|kampanya|"
    r"taksit|peşin|puan|kupon|hediye|ücretsiz|kargo|"
    r"eski\s*fiyat|liste\s*fiyat|başlayan|itibaren",
    re.IGNORECASE,
)


def _clean_price_text(raw: str) -> str:
    """
    Ham metinden tek bir geçerli fiyat çıkarır.

        "Sepete özel 35.999 TL"                    → ""       (gürültü)
        "35.999,00 TL|36.999 TL|Kazancımı gör"     → "35.999,00 TL"
        "Kazancını gör"                            → ""       (sayı yok)
    """
    if not raw:
        return ""

    for line in raw.replace("\n", "|").split("|"):
        line = line.strip()
        if not line or _PRICE_NOISE.search(line):
            continue

        # Kuruşlu format önce (daha kesin)
        m = re.findall(r"[\d.]+,\d{2}\s*TL", line, re.IGNORECASE)
        if m:
            return m[0].strip()

        # Kuruşsuz format
        m = re.findall(r"\b[\d.]{4,}\s*TL", line, re.IGNORECASE)
        if m:
            return m[0].strip()

    return ""


def _parse_price(raw: str) -> float | None:
    """'38.121,00 TL' → 38121.0"""
    cleaned = raw.replace(".", "").replace(",", ".")
    m = _PRICE_RE.search(cleaned)
    try:
        return float(m.group()) if m else None
    except ValueError:
        return None


def _extract_price(page) -> dict:
    """
    Satış fiyatını ve varsa liste fiyatını çeker.

    Returns:
        {"price": "35.999,00 TL", "list_price": "36.999 TL", "discount": True}
    """
    result = {"price": "", "list_price": "", "discount": False}

    # 1. Satış fiyatı — doğru sırayla
    for sel in ("[data-test-id='price']",
                "[data-test-id='default-price']",
                "[data-test-id='price-current-price']"):
        try:
            els = page.locator(sel).all()
            for el in els[:2]:
                try:
                    txt = el.inner_text(timeout=1500).strip()
                except Exception:
                    continue
                cleaned = _clean_price_text(txt)
                if cleaned:
                    result["price"] = cleaned
                    break
            if result["price"]:
                break
        except Exception:
            continue

    # 2. Liste fiyatı (indirim öncesi)
    for sel in ("[data-test-id='prev-price']",
                "[data-test-id='old-price']"):
        try:
            el = page.locator(sel).first
            txt = el.inner_text(timeout=1500).strip()
            cleaned = _clean_price_text(txt)
            if cleaned:
                result["list_price"] = cleaned
                break
        except Exception:
            continue

    # 3. İndirim kontrolü
    p = _parse_price(result["price"])
    lp = _parse_price(result["list_price"])
    if p and lp and lp > p:
        result["discount"] = True
    elif lp and p and lp <= p:
        result["list_price"] = ""      # anlamsız liste fiyatı

    return result


# ─── Tarayıcı ─────────────────────────────────────────────────────────────────

def _new_context(playwright):
    browser = playwright.chromium.launch(
        headless=CRAWL["headless"],
        args=[
            "--disable-blink-features=AutomationControlled",
            "--no-sandbox",
            "--disable-features=IsolateOrigins,site-per-process",
        ],
        slow_mo=50,
    )
    ctx = browser.new_context(
        user_agent=(
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        locale="tr-TR",
        timezone_id="Europe/Istanbul",
        viewport={"width": 1366, "height": 768},
        extra_http_headers={
            "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        },
    )
    ctx.add_init_script("""
        Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
        Object.defineProperty(navigator, 'plugins', { get: () => [1, 2, 3] });
        Object.defineProperty(navigator, 'languages', { get: () => ['tr-TR', 'tr'] });
        window.chrome = { runtime: {} };
    """)
    return browser, ctx


def _apply_stealth(page) -> None:
    try:
        from playwright_stealth import Stealth
        Stealth().apply_stealth_sync(page)
    except ImportError:
        pass


def _scroll(page, total_px: int = 2400, steps: int = 4) -> None:
    step = total_px // steps
    for _ in range(steps):
        page.mouse.wheel(0, step)
        page.wait_for_timeout(CRAWL["scroll_wait_ms"])


def _safe_text(page, selectors: list[str], timeout: int = 3000) -> str:
    for sel in selectors:
        try:
            el = page.locator(sel).first
            el.wait_for(timeout=timeout, state="visible")
            t = el.inner_text(timeout=timeout).strip()
            if t:
                return t
        except Exception:
            continue
    return ""


_PRODUCT_LINK_SELS = [
    "a[href*='-HBC']",
    "a.productCardLink-module_productCardLink__GZ3eU",
    "[class*='productCardLink'] a",
    "[class*='productCard'] a[href*='-HBC']",
    "[class*='productCard'] a",
]


# ─── Kategori tarama ──────────────────────────────────────────────────────────

def scrape_category(category_url: str | None = None,
                    limit: int | None = None) -> list[str]:
    from playwright.sync_api import sync_playwright

    url = category_url or CRAWL["category_url"]
    max_products = limit or CRAWL["product_limit"]
    all_urls: list[str] = []

    with sync_playwright() as pw:
        browser, ctx = _new_context(pw)
        page = ctx.new_page()
        _apply_stealth(page)
        current = url
        page_num = 1

        while len(all_urls) < max_products:
            logger.info(f"Kategori sayfa {page_num}: {current}")
            try:
                page.goto(current, timeout=CRAWL["page_timeout_ms"],
                          wait_until="domcontentloaded")
                page.wait_for_timeout(5000)
                _scroll(page)
                page.wait_for_timeout(2000)
            except Exception as exc:
                logger.warning(f"Sayfa yüklenemedi: {exc}")
                break

            print(f"  [sayfa {page_num}] {page.title()[:40]!r}  "
                  f"{len(page.content())}b")

            found: list[str] = []
            for sel in _PRODUCT_LINK_SELS:
                try:
                    for el in page.locator(sel).all():
                        href = el.get_attribute("href") or ""
                        if "-HBC" in href or "/p-" in href:
                            if href.startswith("/"):
                                href = "https://www.hepsiburada.com" + href
                            if href not in found:
                                found.append(href)
                    if found:
                        break
                except Exception:
                    continue

            if not found:
                try:
                    js = page.evaluate("""
                        () => Array.from(document.querySelectorAll('a[href]'))
                            .map(a => a.href)
                            .filter(h => h.includes('-HBC') || h.includes('/p-'))
                    """)
                    for href in js:
                        if href and href not in found:
                            found.append(href)
                except Exception as exc:
                    logger.warning(f"JS link tarama hatası: {exc}")

            if not found:
                logger.warning(f"Sayfa {page_num}: ürün linki bulunamadı.")
                break

            new_count = 0
            for href in found:
                if href not in all_urls:
                    all_urls.append(href)
                    new_count += 1

            logger.info(f"  +{new_count} yeni link (toplam: {len(all_urls)})")

            if new_count == 0:
                logger.info("Yeni ürün gelmedi — son sayfa.")
                break
            if len(all_urls) >= max_products:
                break

            page_num += 1
            base = url.split("?")[0]
            params = url.split("?")[1] if "?" in url else ""
            current = (f"{base}?sayfa={page_num}&{params}" if params
                       else f"{base}?sayfa={page_num}")

            if page_num > 30:
                logger.info("Maksimum sayfa sayısına ulaşıldı.")
                break

        browser.close()

    result = all_urls[:max_products]
    logger.info(f"Toplam {len(result)} ürün URL'i toplandı.")
    return result


# ─── Tek ürün ─────────────────────────────────────────────────────────────────

def scrape_product(url: str, retries: int | None = None) -> Product | None:
    max_retries = retries if retries is not None else CRAWL["retry_count"]
    for attempt in range(max_retries + 1):
        result = _scrape_once(url)
        if result is not None:
            return result
        if attempt < max_retries:
            time.sleep(1.5)
    return None


def _scrape_once(url: str) -> Product | None:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser, ctx = _new_context(pw)
        page = ctx.new_page()
        _apply_stealth(page)

        try:
            page.goto(url, timeout=CRAWL["page_timeout_ms"],
                      wait_until="domcontentloaded")
            page.wait_for_timeout(4000)
            _scroll(page, total_px=5000, steps=8)
            page.wait_for_timeout(2500)
        except Exception as exc:
            logger.debug(f"Sayfa açılamadı ({url}): {exc}")
            browser.close()
            return None

        title = _safe_text(page, [
            "h1[id='product-name']", "h1.product-name",
            "[data-test-id='title']", "h1",
        ])
        if not title:
            browser.close()
            return None

        price_info = _extract_price(page)

        sku = ""
        try:
            sku = page.evaluate(
                "() => { const m = location.pathname.match(/-(HBC\\w+)/); "
                "return m ? m[1] : ''; }"
            ) or ""
        except Exception:
            pass

        images: list[str] = []
        try:
            imgs = page.locator(
                "[data-test-id='image-gallery'] img, "
                "[class*='productImage'] img, "
                "img[src*='productimages.hepsiburada.net']"
            ).all()
            for img in imgs[:5]:
                src = img.get_attribute("src") or img.get_attribute("data-src") or ""
                if src.startswith("http") and src not in images:
                    images.append(src)
        except Exception:
            pass

        # techSpecs bölümüne kaydır — lazy-load tetiklenir
        try:
            page.evaluate("""
                () => {
                    const el = document.getElementById('techSpecs');
                    if (el) el.scrollIntoView({block:'center'});
                }
            """)
            page.wait_for_timeout(2000)
        except Exception:
            pass

        features = (
            _strategy_techspecs(page)
            or _strategy_jsonld(page)
            or _strategy_next_data(page)
            or _strategy_key_features(page)
        )
        browser.close()

    return Product(
        url=url, title=title,
        price=price_info["price"],
        price_float=_parse_price(price_info["price"]),
        list_price=price_info["list_price"],
        list_price_float=_parse_price(price_info["list_price"]),
        has_discount=price_info["discount"],
        features=features, images=images, sku=sku,
    )


# ─── Toplu kazıma ─────────────────────────────────────────────────────────────

def scrape_products_batch(urls: list[str]) -> list[Product]:
    """Tek tarayıcı oturumunda birden fazla ürünü kazır (~4x hızlı)."""
    from playwright.sync_api import sync_playwright

    products: list[Product] = []

    with sync_playwright() as pw:
        browser, ctx = _new_context(pw)
        page = ctx.new_page()
        _apply_stealth(page)

        for i, url in enumerate(urls, 1):
            try:
                page.goto(url, timeout=CRAWL["page_timeout_ms"],
                          wait_until="domcontentloaded")
                page.wait_for_timeout(3000)
                _scroll(page, total_px=5000, steps=6)
                page.wait_for_timeout(2000)

                title = _safe_text(page, [
                    "h1[id='product-name']", "h1.product-name",
                    "[data-test-id='title']", "h1",
                ])
                if not title:
                    logger.warning(f"[{i}] Başlık yok: {url[:60]}")
                    continue

                price_info = _extract_price(page)

                sku = page.evaluate(
                    "() => { const m = location.pathname.match(/-(HBC\\w+)/); "
                    "return m ? m[1] : ''; }"
                ) or ""

                images = []
                try:
                    for img in page.locator(
                        "img[src*='productimages.hepsiburada.net']"
                    ).all()[:5]:
                        src = img.get_attribute("src") or ""
                        if src.startswith("http") and src not in images:
                            images.append(src)
                except Exception:
                    pass

                try:
                    page.evaluate("""
                        () => {
                            const el = document.getElementById('techSpecs');
                            if (el) el.scrollIntoView({block:'center'});
                        }
                    """)
                    page.wait_for_timeout(1500)
                except Exception:
                    pass

                features = (
                    _strategy_techspecs(page)
                    or _strategy_jsonld(page)
                    or _strategy_key_features(page)
                )

                products.append(Product(
                    url=url, title=title,
                    price=price_info["price"],
                    price_float=_parse_price(price_info["price"]),
                    list_price=price_info["list_price"],
                    list_price_float=_parse_price(price_info["list_price"]),
                    has_discount=price_info["discount"],
                    features=features, images=images, sku=sku,
                ))

                disc = (f" (liste {price_info['list_price']})"
                        if price_info["discount"] else "")
                logger.info(f"[{i}/{len(urls)}] OK {title[:42]} "
                            f"{price_info['price']}{disc} "
                            f"({len(features)} özellik)")
            except Exception as exc:
                logger.warning(f"[{i}/{len(urls)}] HATA {url[:55]} — {exc}")
                continue

        browser.close()

    return products


# ─── Özellik stratejileri ─────────────────────────────────────────────────────

def _strategy_techspecs(page) -> dict[str, str]:
    """#techSpecs div'inden özellikleri çeker (Hepsiburada 2026 yapısı)."""
    try:
        return page.evaluate("""
            () => {
                const result = {};
                const root = document.getElementById('techSpecs');
                if (!root) return result;

                const rows = root.querySelectorAll('tr');
                for (const row of rows) {
                    const cells = row.querySelectorAll('td, th');
                    if (cells.length >= 2) {
                        const k = cells[0].innerText.trim();
                        const v = cells[cells.length - 1].innerText.trim();
                        if (k && v && k !== v && k.length < 60) result[k] = v;
                    }
                }
                if (Object.keys(result).length > 0) return result;

                const items = root.querySelectorAll('li');
                for (const item of items) {
                    const spans = item.querySelectorAll('span, div');
                    if (spans.length >= 2) {
                        const k = spans[0].innerText.trim();
                        const v = spans[spans.length - 1].innerText.trim();
                        if (k && v && k !== v && k.length < 60) result[k] = v;
                    }
                }
                if (Object.keys(result).length > 0) return result;

                const kids = root.querySelectorAll('div, span');
                for (let i = 0; i < kids.length - 1; i++) {
                    const k = (kids[i].innerText || '').trim();
                    const v = (kids[i+1].innerText || '').trim();
                    if (k && v && k !== v &&
                        k.length > 2 && k.length < 50 &&
                        v.length > 0 && v.length < 100 &&
                        !k.includes('\\n') && !v.includes('\\n')) {
                        result[k] = v;
                    }
                }
                return result;
            }
        """) or {}
    except Exception:
        return {}


def _strategy_key_features(page) -> dict[str, str]:
    try:
        return page.evaluate("""
            () => {
                const result = {};
                const root = document.querySelector('[data-test-id="key-features"]');
                if (!root) return result;
                for (const item of root.querySelectorAll('li, div')) {
                    const txt = (item.innerText || '').trim();
                    if (txt.includes(':')) {
                        const idx = txt.indexOf(':');
                        const k = txt.slice(0, idx).trim();
                        const v = txt.slice(idx + 1).trim();
                        if (k && v && k.length < 50) result[k] = v;
                    }
                }
                return result;
            }
        """) or {}
    except Exception:
        return {}


def _strategy_jsonld(page) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        scripts = page.evaluate(
            "() => Array.from("
            "  document.querySelectorAll('script[type=\"application/ld+json\"]')"
            ").map(s => s.textContent)"
        )
        for raw in scripts:
            try:
                data = json.loads(raw)
                if isinstance(data, list):
                    data = data[0]
                if not isinstance(data, dict):
                    continue
                for prop in data.get("additionalProperty", []):
                    k = str(prop.get("name", "")).strip()
                    v = str(prop.get("value", "")).strip()
                    if k and v:
                        out[k] = v
                for src_k, dst_k in [("brand", "Marka"), ("model", "Model")]:
                    val = data.get(src_k)
                    if val and dst_k not in out:
                        if isinstance(val, dict):
                            val = val.get("name", "")
                        if val:
                            out[dst_k] = str(val).strip()
                if out:
                    return out
            except Exception:
                continue
    except Exception:
        pass
    return out


def _strategy_next_data(page) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        nd_text = page.evaluate(
            "() => { const el = document.getElementById('__NEXT_DATA__'); "
            "return el ? el.textContent : null; }"
        )
        if not nd_text:
            return out
        nd = json.loads(nd_text)

        def _walk(obj: Any, depth: int = 0) -> None:
            if depth > 7 or out:
                return
            if isinstance(obj, dict):
                for key in ("attributes", "specifications",
                            "technicalSpecifications", "properties",
                            "productAttributes", "technicalDetails"):
                    arr = obj.get(key)
                    if isinstance(arr, list):
                        for item in arr:
                            if isinstance(item, dict):
                                k = (item.get("name") or item.get("key") or "").strip()
                                v = item.get("value") or item.get("val") or ""
                                if isinstance(v, list):
                                    v = ", ".join(str(x) for x in v)
                                v = str(v).strip()
                                if k and v:
                                    out[k] = v
                for v in obj.values():
                    _walk(v, depth + 1)
            elif isinstance(obj, list):
                for item in obj:
                    _walk(item, depth + 1)

        _walk(nd)
    except Exception:
        pass
    return out