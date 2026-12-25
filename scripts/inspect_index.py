import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import PATHS, ACTIVE_MODEL
from normalizer.normalize import NormalizedProduct, serialize
import numpy as np

print(f"\n{'='*70}")
print("  VEKTÖR UZAYI İNCELEMESİ")
print(f"{'='*70}\n")

# 1. Normalize edilmiş veriyi göster
proc = json.load(open(PATHS["processed_data"], encoding="utf-8"))
print(f"── Normalize Edilmiş Ürünler ({len(proc)}) ──\n")

for i, p in enumerate(proc, 1):
    print(f"[{i}] {p['title'][:60]}")
    print(f"    product_id : {p['product_id']}")
    print(f"    fiyat      : {p['price']}")
    # Dolu olan teknik alanları göster
    filled = {k: v for k, v in p.items()
              if v and isinstance(v, str) and k not in
              ('product_id','url','title','price','site','category','sku')}
    print(f"    Dolu alanlar ({len(filled)}):")
    for k, v in list(filled.items())[:15]:
        print(f"       {k:20} = {v}")
    if len(filled) > 15:
        print(f"       ... ve {len(filled)-15} alan daha")
    print()

# 2. Embedding metnini göster (vektör uzayına giden şey BU)
print(f"\n{'='*70}")
print("  VEKTÖR UZAYINA GİREN METİNLER")
print(f"{'='*70}\n")

for i, p in enumerate(proc, 1):
    obj = NormalizedProduct(**{k: v for k, v in p.items()
                               if k in NormalizedProduct.__dataclass_fields__})
    text = serialize(obj)
    print(f"[{i}] {text}\n")

# 3. Index'i yükle ve vektörleri göster
print(f"\n{'='*70}")
print("  INDEX DURUMU")
print(f"{'='*70}\n")

index_dir = PATHS["index_dir"] / ACTIVE_MODEL
backend = (index_dir / "backend.txt").read_text().strip()
meta = json.load(open(index_dir / "meta.json", encoding="utf-8"))

print(f"Backend      : {backend}")
print(f"Vektör sayısı: {len(meta['ids'])}")
print(f"Product ID'ler: {meta['ids']}")

if backend == "faiss":
    import faiss
    idx = faiss.read_index(str(index_dir / "faiss.index"))
    print(f"Boyut (dim)  : {idx.d}")
    print(f"Toplam vektör: {idx.ntotal}")
    # İlk vektörü çek
    vecs = idx.reconstruct_n(0, min(3, idx.ntotal))
else:
    vecs = np.load(str(index_dir / "vectors.npy"))
    print(f"Boyut (dim)  : {vecs.shape[1]}")
    print(f"Toplam vektör: {vecs.shape[0]}")

print(f"\n── Vektör Örnekleri (ilk 8 boyut) ──\n")
for i, v in enumerate(vecs[:3]):
    norm = np.linalg.norm(v)
    print(f"[{i+1}] {meta['ids'][i]}")
    print(f"    ilk 8 değer: {np.round(v[:8], 4)}")
    print(f"    L2 norm    : {norm:.6f}  (1.0 olmalı = normalize)")
    print()

# 4. Ürünler arası benzerlik matrisi
print(f"\n{'='*70}")
print("  ÜRÜNLER ARASI BENZERLİK MATRİSİ")
print(f"{'='*70}\n")

sim = vecs @ vecs.T
titles = [meta['meta'][pid]['title'][:28] for pid in meta['ids']]

print(f"{'':30}", end="")
for i in range(len(titles)):
    print(f"{'['+str(i+1)+']':>8}", end="")
print()

for i, t in enumerate(titles):
    print(f"[{i+1}] {t:26}", end="")
    for j in range(len(titles)):
        val = sim[i][j]
        mark = "*" if i == j else " "
        print(f"{val:>7.3f}{mark}", end="")
    print()

print(f"\n  (* = kendisiyle karşılaştırma, 1.000 olmalı)")
print(f"  Yüksek değer = daha benzer ürün\n")