# Laptop Finder — Ürün Özellikleri İçin Vektör Benzerliği Sistemi

Bir Hepsiburada gaming laptop linki verin, sistem 7 farklı embedding modeli
ve 6 benzerlik metriğiyle en benzer ürünleri bulup detaylı bir HTML rapor üretsin.

> **Staj Görevi** — Ürün özelliklerinden oluşan metinleri kullanarak benzer
> ürünleri bulan, farklı embedding modelleri ve benzerlik algoritmalarıyla
> çalışabilen, sonuçları karşılaştırabilen bir sistem.

---

## İçindekiler

- [Öne Çıkanlar](#öne-çıkanlar)
- [Kurulum](#kurulum)
- [Hızlı Başlangıç](#hızlı-başlangıç)
- [Mimari](#mimari)
- [Kullanım](#kullanım)
- [Yapılandırma](#yapılandırma)
- [Benchmark Sonuçları](#benchmark-sonuçları)
- [Proje Yapısı](#proje-yapısı)

---

## Öne Çıkanlar

| Özellik | Açıklama |
|---|---|
| **7 embedding modeli** | 6 HuggingFace multilingual model + sıfırdan yazılmış kendi Word2Vec modelim |
| **6 benzerlik metriği** | Cosine, Dot Product, Euclidean, Manhattan, Chebyshev, Angular |
| **Parça bazlı karşılaştırma** | GPU, CPU, RAM, depolama, ekran ayrı ayrı vektörlenir ve ağırlıklandırılır |
| **Hibrit skorlama** | Embedding + Jaccard + N-gram + sayısal yakınlık karışımı |
| **Çevrimdışı çalışma** | Modeller bir kez indirilir, sonra internet gerekmez |
| **Bellek yönetimi** | 9 GB'lık model yığını ~2 GB'da çalışır (kademeli yükleme) |
| **Masaüstü arayüz** | Tüm işlemler tek pencereden — terminal gerekmez |

---

## Kurulum

### Gereksinimler

- Python 3.11+
- ~4 GB disk (embedding modelleri için)
- ~2 GB RAM

### Adımlar

```bash
# 1. Sanal ortam
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux/macOS

# 2. Bağımlılıklar
pip install -r requirements.txt

# 3. Tarayıcı motoru (veri kazıma için)
playwright install chromium

# 4. Embedding modellerini indir (bir kez, ~10 dk)
python scripts/download_models.py
```

Model durumunu kontrol etmek için:

```bash
python scripts/download_models.py --check
```

---

## Hızlı Başlangıç

```bash
python run_gui.py
```

Arayüz açılır. Sırayla:

1. **Veri Toplama** → ürün sayısını gir → *Toplamayı Başlat*
2. **Modeller** → *Tümü* → *Index Oluştur*
3. **Arama** → Hepsiburada ürün linki yapıştır → *Ara*

Rapor otomatik olarak tarayıcıda açılır.

---

## Mimari

```
Hepsiburada
    │  Playwright ile kazıma (bir kez)
    ▼
data/raw/products.json
    │  Normalizasyon: alan eşleme, birim standardı, başlıktan çıkarım
    ▼
NormalizedProduct  ──►  7 parçaya ayrılır
    │                    gpu · cpu · ram · storage · screen · os · brand
    │
    │  Her model, her parçayı ayrı embed eder
    ▼
index/<model>/<parça>/vectors.npy      (float16, mmap)
```

### Arama akışı

```
Ürün URL'i
    │  Playwright ile anlık kazıma (~20 sn)
    ▼
Normalize + parçalara ayır
    │
    ├─► Model 1 ─┐
    ├─► Model 2 ─┤   her parça × her metrik
    ├─►   ...    ├─► parça_skoru = metriklerin ortalaması
    └─► Model 7 ─┘   model_skoru = Σ(parça × ağırlık) ÷ Σ(ağırlık)
                     │
                     ▼
              embedding_skoru = model skorlarının ortalaması
                     │
                     ▼  (hibrit modda)
              final = emb×0.55 + jaccard×0.15 + ngram×0.15 + numeric×0.15
                     │
                     ▼
              HTML rapor
```

### Neden parça bazlı?

Ürünün tamamını tek metin olarak embed etmek bilgi kaybettirir. Parça bazlı
yaklaşımda "GPU çok farklı ama RAM aynı" gibi ayrımlar korunur ve her parçaya
farklı ağırlık verilebilir.

| Parça | Ağırlık | İçerdiği alanlar |
|---|---|---|
| Ekran Kartı | 2.0 | gpu, gpu_vram, gpu_vram_type |
| İşlemci | 2.0 | cpu, nesil, çekirdek, hız, önbellek |
| Bellek | 2.0 | ram, tip, hız, yuva |
| Depolama | 1.5 | storage, tip, hdd, emmc |
| Ekran | 1.2 | panel_type, screen_size, resolution |
| Marka & Model | 1.0 | brand, model |
| İşletim Sistemi | 0.2 | os |

Ağırlıklar **Ayarlar** sekmesinden değiştirilebilir.

### Neden hibrit?

Embedding modelleri anlamsal yakınlığı yakalar ama **sayısal büyüklüğe kördür**.
`RTX 2050` ile `RTX 5060` metinsel olarak çok benzer görünür.

Hibrit mod üç ölçüt daha ekler:

| Bileşen | Ağırlık | Ne ölçer |
|---|---|---|
| Embedding | 0.55 | Anlamsal yakınlık (7 modelin ortalaması) |
| Jaccard | 0.15 | Ortak kelime oranı — tam eşleşmeleri ödüllendirir |
| N-gram | 0.15 | Karakter örtüşmesi — `RTX4060` ≈ `RTX 4060` |
| Numeric | 0.15 | Sayısal oran — `16 GB` vs `32 GB` = 0.50 |

Her üçü de **her parça için ayrı** hesaplanır, sonra parça ağırlıklarıyla ortalanır.

---

## Kullanım

### Arayüz

| Sekme | İşlev |
|---|---|
| **Veri Toplama** | Kategori URL'i, ürün sayısı, fiyat düzeltme |
| **Ürünler** | Kazınan ürünler tablosu, filtreleme |
| **Normalizasyon** | 10 temizleme adımı, canlı önizleme |
| **Modeller** | Model seçimi, index durumu (●/○), kendi modelini eğit |
| **Arama** | URL, metrik seçimi, hibrit mod |
| **Ayarlar** | RAM limiti, parça ağırlıkları, klasör kısayolları |

### Komut satırı

```bash
# Veri toplama
python scripts/01_crawl.py --limit 600

# Index oluşturma
python scripts/build_component_index.py
python scripts/build_component_index.py --models minilm-multilingual

# Kendi modelini eğitme
python scripts/train_custom_model.py --dim 128 --epochs 10

# Performans analizi
python scripts/benchmark.py
python scripts/benchmark.py --models minilm-multilingual --queries 10

# Model indirme
python scripts/download_models.py
python scripts/download_models.py --check
```

---

## Yapılandırma

Tüm ayarlar `config/settings.py` içinde:

```python
# RAM tavanı — aşılırsa konsola uyarı düşer
RAM_LIMIT_BYTES = 2 * 1024 * 1024 * 1024        # 2 GB

# Aynı anda bellekte tutulacak model bütçesi
# Bunu aşan modeller sırayla yüklenip boşaltılır
MODEL_MEMORY_BUDGET = 1400 * 1024 * 1024        # 1.4 GB

# Modeller sadece yerel dosyadan mı yüklensin?
# NOT: Bu ayar ürün kazımayı etkilemez — o her zaman internete çıkar
MODELS_OFFLINE_ONLY = True

# Vektör depolama — float16 belleği yarıya indirir
VECTOR_DTYPE = "float16"
USE_MMAP = True                                  # index diskte kalır

# Kazıma
CRAWL = {
    "category_url": "https://www.hepsiburada.com/...",
    "product_limit": 300,
    "headless": False,          # bot korumasını aşmak için görünür mod
}
```

### Yeni model eklemek

`MODELS` sözlüğüne bir blok eklemek yeterli:

```python
"yeni-model": {
    "hf_name": "kuruluş/model-adı",
    "dim": 768,
    "max_seq_len": 512,
    "use_prefix": False,
    "prefix_query": "",
    "prefix_passage": "",
    "approx_ram_mb": 1100,
    "tier": "heavy",            # "light" = birlikte yüklenir
    "note": "Açıklama",
},
```

Sonra:

```bash
python scripts/download_models.py --models yeni-model
```

Arayüzde Modeller → Index Oluştur.

---

## Benchmark Sonuçları

560 ürün, 20 sorgu örneği, CPU üzerinde:

| Model | Dim | Embedding | Sorgu | RAM | Index | Self-Ret. | Konsensüs |
|---|---:|---:|---:|---:|---:|---:|---:|
| **custom-word2vec** | 128 | **0.2 ms** | **0.9 ms** | **9 MB** | 1.8 MB | 100% | 0.570 |
| minilm-multilingual | 384 | 18.8 ms | 47.7 ms | 219 MB | 3.9 MB | 100% | 0.532 |
| labse | 768 | 60.4 ms | 176.2 ms | 90 MB | 7.1 MB | 100% | 0.610 |
| multilingual-e5-base | 768 | 69.4 ms | 142.8 ms | 242 MB | 7.1 MB | 100% | **0.631** |
| mpnet-multilingual | 768 | 80.2 ms | 164.3 ms | 234 MB | 7.1 MB | 100% | 0.616 |
| bge-m3 | 1024 | 219.8 ms | 687.8 ms | 620 MB | 9.2 MB | 100% | 0.612 |
| multilingual-e5-large | 1024 | 297.9 ms | 554.0 ms | 246 MB | 9.2 MB | 95% | 0.564 |

**Self-Retrieval**: index'teki bir ürünü sorgu olarak verince kendini #1 sırada
bulma oranı — kalite göstergesi.

**Konsensüs**: diğer modellerle top-5 komşu örtüşmesi (Jaccard). Yüksekse model
diğerleriyle aynı sonuçlara varıyor.

Kendi Word2Vec modelim bge-m3'ten **764× hızlı**, **69× hafif** ve
self-retrieval'de aynı başarıyı gösteriyor. Konsensüs skoru (0.570)
büyük transformer modellerinin aralığında (0.53–0.63).

Yeniden ölçmek için:

```bash
python scripts/benchmark.py
```

---

## Proje Yapısı

```
laptop_finder/
├── config/
│   ├── settings.py            # Tüm ayarlar
│   ├── logger.py              # Loguru yapılandırması
│   └── ram_guard.py           # Bellek izleme
│
├── crawler/
│   └── hepsiburada.py         # Playwright scraper (4 strateji)
│
├── normalizer/
│   ├── normalize.py           # Alan eşleme + değer standardı
│   ├── components.py          # Parça tanımları ve ağırlıkları
│   └── text_norm.py           # Genel metin temizleme
│
├── embedder/
│   ├── model.py               # HuggingFace model sarmalayıcı
│   ├── custom_word2vec.py     # Sıfırdan Skip-gram implementasyonu
│   ├── custom_adapter.py      # Kendi modelim → Embedder arayüzü
│   └── factory.py             # Model seçici
│
├── similarity/
│   ├── metrics.py             # 6 standart metrik
│   └── custom.py              # Jaccard, N-gram, Numeric, TF-IDF
│
├── vector_index/
│   └── component_index.py     # Parça bazlı index (float16 + mmap)
│
├── search/
│   └── component_ensemble.py  # Ensemble arama motoru
│
├── reporter/
│   └── component_report.py    # HTML rapor üreteci
│
├── gui/
│   └── app.py                 # Tkinter masaüstü arayüz
│
├── scripts/
│   ├── 01_crawl.py            # Veri toplama
│   ├── benchmark.py        # Performans analizi
│   ├── build_component_index.py
│   ├── train_custom_model.py
│   └── download_models.py
│
├── data/
│   ├── raw/products.json      # Ham kazıma çıktısı
│   └── processed/             # Normalize edilmiş veri
│
├── index/<model>/<parça>/     # Vektör index'leri
├── models/hf/                 # İndirilmiş embedding modelleri
├── models/custom_w2v/         # Eğitilmiş kendi modelim
├── reports/                   # HTML raporlar
└── run_gui.py                 # Başlatıcı
```

---

## Kendi Embedding Modelim

`embedder/custom_word2vec.py` — hazır kütüphane kullanılmadan yazılmış
Skip-gram (Word2Vec) implementasyonu.

İçerdikleri:

- **Vocabulary**: frekans tabanlı sözlük, subsampling, negatif örnekleme tablosu
- **SkipGramModel**: iki embedding matrisi, elle türetilmiş gradyanlar
- **Negative sampling**: `P(w) ∝ freq(w)^0.75` dağılımı
- **Dinamik pencere**: yakın kelimelere daha fazla ağırlık
- **Lineer öğrenme oranı azalması**
- **IDF ağırlıklı belge vektörü**: nadir kelimeler daha etkili
- **Sağlık kontrolü**: `collapse_score` ile vektör çöküşü tespiti

Eğitim:

```bash
python scripts/train_custom_model.py --dim 128 --window 5 --epochs 10 --negatives 10
```

Kalite kontrolü (eğitim sonrası otomatik çalışır):

```
rtx        → 4060(0.78), 4050(0.74), gddr5(0.74)
intel      → 14450hx(0.75), 13500hx(0.73), core(0.73), i3(0.72)
ryzen      → amd(0.84), 7435hs(0.84), 9955hx(0.80)
lenovo     → dell(0.77), hp(0.76), asus(0.70)
144        → 165(0.85), 1920x1080(0.71), fhd(0.70)
```

Model hiç etiket verilmeden marka, CPU serisi, GPU numarası ve ekran
özelliklerini kendiliğinden gruplandırmış.

---

## Lisans

Eğitim amaçlı staj projesi.