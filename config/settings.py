"""
config/settings.py
==================
Tüm proje ayarları tek yerden yönetilir.

Bellek stratejisi:
    Modeller ağırlık sınıflarına ayrılır. Hafif olanlar birlikte
    bellekte tutulur, ağır olanlar sırayla yüklenip boşaltılır.
    Böylece RAM tavanı aşılmadan tüm modeller kullanılabilir.
"""

from __future__ import annotations
from pathlib import Path

# ─── Proje kökü ───────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent

# ─── RAM Yönetimi ─────────────────────────────────────────────────────────────
# Sistem toplam RAM tavanı. Aşılırsa konsola uyarı düşer.
# None → sınır yok
RAM_LIMIT_BYTES: int | None = 2 * 1024 * 1024 * 1024      # 2 GB

# Aynı anda bellekte tutulabilecek model bütçesi (byte).
# Bu bütçeyi aşan modeller sırayla yüklenip boşaltılır.
MODEL_MEMORY_BUDGET: int = 1400 * 1024 * 1024              # 1.4 GB

# ─── Model Dosya Yolu ─────────────────────────────────────────────────────────
# Modeller bir kez indirilip buraya kaydedilir; sonra tamamen çevrimdışı çalışır.
#   python scripts/download_models.py
LOCAL_MODEL_DIR = ROOT / "models" / "hf"

# True → sadece yerel dosyadan yükle, internete hiç çıkma
OFFLINE_MODE: bool = True

# ─── Crawl Ayarları ───────────────────────────────────────────────────────────
CRAWL = {
    "site": "hepsiburada",
    "category_url": "https://www.hepsiburada.com/laptop-notebook-dizustu-bilgisayarlar-c-98?filtreler=kullanimamaci:Oyun%20ve%20E%C4%9Flence,Oyun",
    "product_limit": 300,
    "headless": False,
    "page_timeout_ms": 30_000,
    "scroll_wait_ms": 800,
    "retry_count": 2,
}

# ─── Embedding Modelleri ──────────────────────────────────────────────────────
ACTIVE_MODEL = "multilingual-e5-base"

# tier: "light" → birlikte yüklenir · "heavy" → sırayla yüklenip boşaltılır
MODELS: dict[str, dict] = {
    "bge-m3": {
        "hf_name": "BAAI/bge-m3",
        "dim": 1024,
        "max_seq_len": 8192,
        "use_prefix": False,
        "prefix_query": "",
        "prefix_passage": "",
        "approx_ram_mb": 2300,
        "tier": "heavy",
        "note": "En yüksek doğruluk, en ağır model",
    },
    "multilingual-e5-base": {
        "hf_name": "intfloat/multilingual-e5-base",
        "dim": 768,
        "max_seq_len": 512,
        "use_prefix": True,
        "prefix_query": "query: ",
        "prefix_passage": "query: ",
        "approx_ram_mb": 1100,
        "tier": "heavy",
        "note": "Hız/doğruluk dengesi, Türkçe güçlü",
    },
    "multilingual-e5-large": {
        "hf_name": "intfloat/multilingual-e5-large",
        "dim": 1024,
        "max_seq_len": 512,
        "use_prefix": True,
        "prefix_query": "query: ",
        "prefix_passage": "query: ",
        "approx_ram_mb": 2300,
        "tier": "heavy",
        "note": "e5-base'den daha doğru, daha yavaş",
    },
    "mpnet-multilingual": {
        "hf_name": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        "dim": 768,
        "max_seq_len": 128,
        "use_prefix": False,
        "prefix_query": "",
        "prefix_passage": "",
        "approx_ram_mb": 1100,
        "tier": "heavy",
        "note": "Hızlı, 50+ dil",
    },
    "minilm-multilingual": {
        "hf_name": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "dim": 384,
        "max_seq_len": 128,
        "use_prefix": False,
        "prefix_query": "",
        "prefix_passage": "",
        "approx_ram_mb": 480,
        "tier": "light",
        "note": "En hafif, en hızlı, RAM dostu",
    },
    "labse": {
        "hf_name": "sentence-transformers/LaBSE",
        "dim": 768,
        "max_seq_len": 256,
        "use_prefix": False,
        "prefix_query": "",
        "prefix_passage": "",
        "approx_ram_mb": 1800,
        "tier": "heavy",
        "note": "109 dil desteği, Google BERT tabanlı",
    },
}

# Kendi modelim — HF değil, yerel Word2Vec
CUSTOM_MODEL_RAM_MB = 60
CUSTOM_MODEL_TIER = "light"

# ─── Vektör Depolama ──────────────────────────────────────────────────────────
# float16 → bellek yarıya iner, doğruluk kaybı ihmal edilebilir (~0.001)
VECTOR_DTYPE = "float16"

# mmap → index dosyası diskte kalır, RAM'e kopyalanmaz
USE_MMAP = True

# ─── Arama ────────────────────────────────────────────────────────────────────
SEARCH = {
    "top_k": 20,
    "min_score": 0.0,
}

# ─── Dosya Yolları ────────────────────────────────────────────────────────────
PATHS = {
    "raw_data":          ROOT / "data" / "raw" / "products.json",
    "processed_data":    ROOT / "data" / "processed" / "products.json",
    "index_dir":         ROOT / "index",
    "models_dir":        ROOT / "models",
    "local_models":      LOCAL_MODEL_DIR,
    "reports_dir":       ROOT / "reports",
    "logs_dir":          ROOT / "logs",
    "benchmark_results": ROOT / "data" / "processed" / "benchmark.json",
}

# ─── Rapor ────────────────────────────────────────────────────────────────────
REPORT = {
    "format": "html",
    "open_browser": True,
    "max_results_in_report": 100,
}

# ─── Log ──────────────────────────────────────────────────────────────────────
LOG = {
    "level": "INFO",
    "rotation": "10 MB",
    "retention": "30 days",
}

# ─── Batch ────────────────────────────────────────────────────────────────────
EMBEDDING_BATCH_SIZE = 64        # daha büyük batch = daha hızlı embedding
DEVICE = "cpu"

# ─── Geriye Uyumluluk ─────────────────────────────────────────────────────────
# Eski modüller bu adları arıyorsa diye korunuyor.
VECTOR_BACKEND = "numpy"     # artık kullanılmıyor — ComponentIndex sabit numpy