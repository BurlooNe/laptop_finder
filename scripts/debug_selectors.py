import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from playwright.sync_api import sync_playwright
from config.settings import CRAWL

url = CRAWL["category_url"]
print(f"\nURL: {url}\n{'='*60}")

with sync_playwright() as p:
    browser = p.chromium.launch(headless=False)
    ctx = browser.new_context(
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        locale="tr-TR",
    )
    page = ctx.new_page()
    page.set_extra_http_headers({"Accept-Language": "tr-TR,tr;q=0.9"})
    page.goto(url, timeout=40000, wait_until="domcontentloaded")
    page.wait_for_timeout(6000)
    for _ in range(4):
        page.mouse.wheel(0, 600)
        page.wait_for_timeout(800)
    page.wait_for_timeout(2000)

    print(f"Başlık  : {page.title()!r}")
    print(f"HTML    : {len(page.content())} byte")

    links = page.evaluate("""
        () => Array.from(document.querySelectorAll('a[href]'))
            .map(a => ({href: a.href, cls: a.className.slice(0,80)}))
            .filter(x => x.href.includes('/p-') || x.href.includes('-HBC'))
    """)
    print(f"\n── Ürün linkleri: {len(links)} adet ──")
    for lnk in links[:3]:
        print(f"  href : {lnk['href'][:70]}")
        print(f"  class: {lnk['cls']}")

    print("\n── CSS Seçici Testi ──")
    for sel in [
        "a[data-test-id='product-card-name']",
        "a[href*='/p-']",
        "a[href*='-HBC']",
        "[class*='productCard'] a",
        "[class*='ProductCard'] a",
        "[class*='product-card'] a",
        "li a[href*='/p-']",
        "article a[href*='/p-']",
    ]:
        count = page.locator(sel).count()
        print(f"  {'✓ '+str(count)+' eleman' if count > 0 else '✗ 0':15}  {sel}")

    print("\n10sn bekliyor…")
    page.wait_for_timeout(10000)
    browser.close()