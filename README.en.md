# Laptop Finder — Vector Similarity System for Product Specifications

Give it a Hepsiburada gaming laptop URL; the system finds the most similar
products using 7 embedding models and 6 similarity metrics, then generates a
detailed HTML report.

> **Internship Assignment** — A system that finds similar products from
> specification text, works with different embedding models and similarity
> algorithms, and compares the results.

---

## Contents

- [Highlights](#highlights)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [Usage](#usage)
- [Configuration](#configuration)
- [Benchmark Results](#benchmark-results)
- [Project Layout](#project-layout)

---

## Highlights

| Feature | Description |
|---|---|
| **7 embedding models** | 6 HuggingFace multilingual models + a Word2Vec model written from scratch |
| **6 similarity metrics** | Cosine, Dot Product, Euclidean, Manhattan, Chebyshev, Angular |
| **Component-wise comparison** | GPU, CPU, RAM, storage, display are vectorised and weighted separately |
| **Hybrid scoring** | Embedding + Jaccard + N-gram + numeric proximity |
| **Offline operation** | Models are downloaded once; no internet needed afterwards |
| **Memory management** | A 9 GB model stack runs within ~2 GB via tiered loading |
| **Desktop GUI** | Every operation in one window — no terminal required |

---

## Installation

### Requirements

- Python 3.11+
- ~4 GB disk (for embedding models)
- ~2 GB RAM

### Steps

```bash
# 1. Virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux/macOS

# 2. Dependencies
pip install -r requirements.txt

# 3. Browser engine (for scraping)
playwright install chromium

# 4. Download embedding models (once, ~10 min)
python scripts/download_models.py
```

Check model status:

```bash
python scripts/download_models.py --check
```

---

## Quick Start

```bash
python run_gui.py
```

The GUI opens. In order:

1. **Veri Toplama** (Data Collection) → set product count → *Toplamayı Başlat*
2. **Modeller** (Models) → *Tümü* → *Index Oluştur*
3. **Arama** (Search) → paste a Hepsiburada product URL → *Ara*

The report opens automatically in your browser.

---

## Architecture

```
Hepsiburada
    │  Scraped with Playwright (once)
    ▼
data/raw/products.json
    │  Normalisation: field mapping, unit standardisation, title extraction
    ▼
NormalizedProduct  ──►  split into 7 components
    │                    gpu · cpu · ram · storage · screen · os · brand
    │
    │  Each model embeds each component separately
    ▼
index/<model>/<component>/vectors.npy      (float16, mmap)
```

### Search flow

```
Product URL
    │  Live scrape with Playwright (~20 s)
    ▼
Normalise + split into components
    │
    ├─► Model 1 ─┐
    ├─► Model 2 ─┤   each component × each metric
    ├─►   ...    ├─► component_score = mean of metrics
    └─► Model 7 ─┘   model_score = Σ(component × weight) ÷ Σ(weight)
                     │
                     ▼
              embedding_score = mean of model scores
                     │
                     ▼  (in hybrid mode)
              final = emb×0.55 + jaccard×0.15 + ngram×0.15 + numeric×0.15
                     │
                     ▼
              HTML report
```

### Why component-wise?

Embedding the whole product as a single text loses information. The
component-wise approach preserves distinctions such as "the GPU differs greatly
but the RAM is identical" and lets each component carry its own weight.

| Component | Weight | Fields |
|---|---|---|
| Graphics Card | 2.0 | gpu, gpu_vram, gpu_vram_type |
| Processor | 2.0 | cpu, generation, cores, speed, cache |
| Memory | 2.0 | ram, type, speed, slots |
| Storage | 1.5 | storage, type, hdd, emmc |
| Display | 1.2 | panel_type, screen_size, resolution |
| Brand & Model | 1.0 | brand, model |
| Operating System | 0.2 | os |

Weights are adjustable from the **Ayarlar** (Settings) tab.

### Why hybrid?

Embedding models capture semantic proximity but are **blind to numeric
magnitude**. `RTX 2050` and `RTX 5060` look textually very similar.

Hybrid mode adds three more measures:

| Component | Weight | What it measures |
|---|---|---|
| Embedding | 0.55 | Semantic proximity (mean of 7 models) |
| Jaccard | 0.15 | Shared token ratio — rewards exact matches |
| N-gram | 0.15 | Character overlap — `RTX4060` ≈ `RTX 4060` |
| Numeric | 0.15 | Numeric ratio — `16 GB` vs `32 GB` = 0.50 |

All three are computed **per component**, then averaged with component weights.

---

## Usage

### GUI

| Tab | Purpose |
|---|---|
| **Veri Toplama** | Category URL, product count, price correction |
| **Ürünler** | Scraped product table, filtering |
| **Normalizasyon** | 10 cleaning steps, live preview |
| **Modeller** | Model selection, index status (●/○), train your own model |
| **Arama** | URL, metric selection, hybrid mode |
| **Ayarlar** | RAM limit, component weights, folder shortcuts |

### Command line

```bash
# Data collection
python scripts/01_crawl.py --limit 600

# Index building
python scripts/build_component_index.py
python scripts/build_component_index.py --models minilm-multilingual

# Train your own model
python scripts/train_custom_model.py --dim 128 --epochs 10

# Performance analysis
python scripts/benchmark.py
python scripts/benchmark.py --models minilm-multilingual --queries 10

# Model download
python scripts/download_models.py
python scripts/download_models.py --check
```

---

## Configuration

All settings live in `config/settings.py`:

```python
# RAM ceiling — a warning is logged if exceeded
RAM_LIMIT_BYTES = 2 * 1024 * 1024 * 1024        # 2 GB

# Budget for models held in memory simultaneously.
# Models exceeding this are loaded and unloaded sequentially.
MODEL_MEMORY_BUDGET = 1400 * 1024 * 1024        # 1.4 GB

# Load models only from local files?
# NOTE: this does not affect scraping — that always goes online.
MODELS_OFFLINE_ONLY = True

# Vector storage — float16 halves memory usage
VECTOR_DTYPE = "float16"
USE_MMAP = True                                  # index stays on disk

# Scraping
CRAWL = {
    "category_url": "https://www.hepsiburada.com/...",
    "product_limit": 300,
    "headless": False,          # visible mode bypasses bot protection
}
```

### Adding a new model

One block in the `MODELS` dictionary is enough:

```python
"new-model": {
    "hf_name": "org/model-name",
    "dim": 768,
    "max_seq_len": 512,
    "use_prefix": False,
    "prefix_query": "",
    "prefix_passage": "",
    "approx_ram_mb": 1100,
    "tier": "heavy",            # "light" = loaded alongside others
    "note": "Description",
},
```

Then:

```bash
python scripts/download_models.py --models new-model
```

And in the GUI: Modeller → Index Oluştur.

---

## Benchmark Results

560 products, 20 query samples, on CPU:

| Model | Dim | Embedding | Query | RAM | Index | Self-Ret. | Consensus |
|---|---:|---:|---:|---:|---:|---:|---:|
| **custom-word2vec** | 128 | **0.2 ms** | **0.9 ms** | **9 MB** | 1.8 MB | 100% | 0.570 |
| minilm-multilingual | 384 | 18.8 ms | 47.7 ms | 219 MB | 3.9 MB | 100% | 0.532 |
| labse | 768 | 60.4 ms | 176.2 ms | 90 MB | 7.1 MB | 100% | 0.610 |
| multilingual-e5-base | 768 | 69.4 ms | 142.8 ms | 242 MB | 7.1 MB | 100% | **0.631** |
| mpnet-multilingual | 768 | 80.2 ms | 164.3 ms | 234 MB | 7.1 MB | 100% | 0.616 |
| bge-m3 | 1024 | 219.8 ms | 687.8 ms | 620 MB | 9.2 MB | 100% | 0.612 |
| multilingual-e5-large | 1024 | 297.9 ms | 554.0 ms | 246 MB | 9.2 MB | 95% | 0.564 |

**Self-Retrieval**: the rate at which a product from the index, used as a query,
retrieves itself at rank #1 — a quality indicator.

**Consensus**: top-5 neighbour overlap with other models (Jaccard). A high value
means the model reaches the same conclusions as the others.

The custom Word2Vec model is **764× faster** and **69× lighter** than bge-m3
while matching its self-retrieval score. Its consensus (0.570) sits within the
range of the large transformer models (0.53–0.63).

To re-run:

```bash
python scripts/benchmark.py
```

---

## Project Layout

```
laptop_finder/
├── config/
│   ├── settings.py            # All settings
│   ├── logger.py              # Loguru configuration
│   └── ram_guard.py           # Memory monitoring
│
├── crawler/
│   └── hepsiburada.py         # Playwright scraper (4 strategies)
│
├── normalizer/
│   ├── normalize.py           # Field mapping + value standardisation
│   ├── components.py          # Component definitions and weights
│   └── text_norm.py           # General text cleaning
│
├── embedder/
│   ├── model.py               # HuggingFace model wrapper
│   ├── custom_word2vec.py     # Skip-gram implementation from scratch
│   ├── custom_adapter.py      # Custom model → Embedder interface
│   └── factory.py             # Model selector
│
├── similarity/
│   ├── metrics.py             # 6 standard metrics
│   └── custom.py              # Jaccard, N-gram, Numeric, TF-IDF
│
├── vector_index/
│   └── component_index.py     # Component-wise index (float16 + mmap)
│
├── search/
│   └── component_ensemble.py  # Ensemble search engine
│
├── reporter/
│   └── component_report.py    # HTML report generator
│
├── gui/
│   └── app.py                 # Tkinter desktop GUI
│
├── scripts/
│   ├── 01_crawl.py            # Data collection
│   ├── benchmark.py        # Performance analysis
│   ├── build_component_index.py
│   ├── train_custom_model.py
│   └── download_models.py
│
├── data/
│   ├── raw/products.json      # Raw scrape output
│   └── processed/             # Normalised data
│
├── index/<model>/<component>/ # Vector indices
├── models/hf/                 # Downloaded embedding models
├── models/custom_w2v/         # Trained custom model
├── reports/                   # HTML reports
└── run_gui.py                 # Launcher
```

---

## Custom Embedding Model

`embedder/custom_word2vec.py` — a Skip-gram (Word2Vec) implementation written
without any ready-made library.

What it includes:

- **Vocabulary**: frequency-based vocab, subsampling, negative sampling table
- **SkipGramModel**: two embedding matrices, hand-derived gradients
- **Negative sampling**: `P(w) ∝ freq(w)^0.75` distribution
- **Dynamic window**: nearby words weighted more heavily
- **Linear learning-rate decay**
- **IDF-weighted document vector**: rare words carry more influence
- **Health check**: `collapse_score` detects vector collapse

Training:

```bash
python scripts/train_custom_model.py --dim 128 --window 5 --epochs 10 --negatives 10
```

Quality check (runs automatically after training):

```
rtx        → 4060(0.78), 4050(0.74), gddr5(0.74)
intel      → 14450hx(0.75), 13500hx(0.73), core(0.73), i3(0.72)
ryzen      → amd(0.84), 7435hs(0.84), 9955hx(0.80)
lenovo     → dell(0.77), hp(0.76), asus(0.70)
144        → 165(0.85), 1920x1080(0.71), fhd(0.70)
```

The model grouped brands, CPU series, GPU numbers and display features on its
own, without any labels.

---

## Licence

Educational internship project.