import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from playwright.sync_api import sync_playwright

# data/raw/products.json'dan ilk ürünün URL'ini al
data = json.load(open("data/raw/products.json", encoding="utf-8"))
url = data[0]["url"]
print(f"\nURL: {url}\n{'='*60}")

with sync_playwright() as p:
    browser = p.chromium.launch(headless=False, slow_mo=50)
    ctx = browser.new_context(
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        locale="tr-TR",
        viewport={"width": 1366, "height": 768},
    )
    ctx.add_init_script("Object.defineProperty(navigator,'webdriver',{get:()=>undefined});")
    page = ctx.new_page()
    page.goto(url, timeout=40000, wait_until="domcontentloaded")
    page.wait_for_timeout(5000)
    for _ in range(5):
        page.mouse.wheel(0, 800)
        page.wait_for_timeout(700)
    page.wait_for_timeout(3000)

    print(f"Başlık: {page.title()[:60]!r}")
    print(f"HTML  : {len(page.content())} byte\n")

    # JSON-LD var mı
    lds = page.evaluate("""
        () => Array.from(document.querySelectorAll('script[type="application/ld+json"]'))
              .map(s => s.textContent.slice(0, 200))
    """)
    print(f"── JSON-LD script sayısı: {len(lds)} ──")
    for ld in lds[:2]:
        print(f"  {ld[:150]}...")

    # __NEXT_DATA__ var mı
    nd = page.evaluate("() => { const e = document.getElementById('__NEXT_DATA__'); return e ? e.textContent.length : 0; }")
    print(f"\n── __NEXT_DATA__: {nd} byte ──")

    # Tablo satırları
    print("\n── Tablo / Özellik Testi ──")
    for sel in [
        "table tr", "#technicalSpecifications tr",
        "[class*='spec'] tr", "[class*='Spec'] tr",
        "[class*='attribute'] tr", "[class*='ozellik'] tr",
        "[class*='tech'] tr", "[class*='Tech'] tr",
        "[data-test-id*='spec']", "[data-test-id*='attribute']",
        "li[class*='spec']", "[class*='property']",
    ]:
        try:
            c = page.locator(sel).count()
            print(f"  {'✓ '+str(c) if c else '✗ 0':10}  {sel}")
        except Exception as e:
            print(f"  {'HATA':10}  {sel}")

    # Fiyat testi
    print("\n── Fiyat Testi ──")
    for sel in [
        "[data-test-id='price-current-price']", "[class*='finalPrice']",
        "[class*='price']", "[itemprop='price']", "[class*='Price']",
    ]:
        try:
            c = page.locator(sel).count()
            txt = page.locator(sel).first.inner_text(timeout=1500)[:30] if c else ""
            print(f"  {'✓ '+str(c) if c else '✗ 0':10}  {sel}  →  {txt!r}")
        except Exception:
            print(f"  {'✗':10}  {sel}")

    # Gerçek tablo içeriği örneği
    print("\n── İlk tablo satırları (varsa) ──")
    try:
        rows = page.locator("table tr").all()[:5]
        for r in rows:
            print(f"  {r.inner_text(timeout=1000)[:70]!r}")
    except Exception as e:
        print(f"  Tablo bulunamadı: {e}")
# ── Özellik tablosunu ara ──────────────────────────────────────
    print("\n── Özellik Tablosu Arama ──")
    
    # Bilinen laptop özelliklerini içeren elementi bul
    keywords = ["Ekran Kartı", "İşlemci", "RAM", "Bellek", "Ekran Boyutu", "İşletim Sistemi"]
    
    found = page.evaluate("""
        (keywords) => {
            const results = [];
            const all = document.querySelectorAll('*');
            for (const el of all) {
                const txt = el.textContent || '';
                if (txt.length > 2000) continue;
                const matches = keywords.filter(k => txt.includes(k)).length;
                if (matches >= 3) {
                    results.push({
                        tag: el.tagName,
                        cls: (el.className || '').toString().slice(0, 70),
                        id: el.id || '',
                        matches: matches,
                        preview: txt.replace(/\\s+/g, ' ').slice(0, 120)
                    });
                }
            }
            return results.slice(0, 8);
        }
    """, keywords)
    
    for f in found:
        print(f"  <{f['tag']}> class={f['cls']!r}")
        print(f"     id={f['id']!r}  eşleşme={f['matches']}")
        print(f"     içerik: {f['preview']}")
        print()

    # JSON-LD tam içeriği
    print("\n── JSON-LD Tam İçerik (ilk 1500 karakter) ──")
    full_ld = page.evaluate("""
        () => Array.from(document.querySelectorAll('script[type="application/ld+json"]'))
              .map(s => s.textContent)
    """)
    for i, ld in enumerate(full_ld):
        print(f"\n  [JSON-LD #{i+1}]")
        print(f"  {ld[:1500]}")

    # Tüm data-test-id'ler
    print("\n── Tüm data-test-id değerleri ──")
    tids = page.evaluate("""
        () => [...new Set(Array.from(document.querySelectorAll('[data-test-id]'))
              .map(e => e.getAttribute('data-test-id')))]
    """)
    for t in tids[:40]:
        print(f"  {t}")
    print("\n15 saniye açık kalacak…")
    page.wait_for_timeout(15000)
    browser.close()