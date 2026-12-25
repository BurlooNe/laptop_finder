"""
scripts/download_models.py
===========================
Embedding modellerini bir kez indirip yerel klasöre kaydeder.

Bundan sonra sistem tamamen çevrimdışı çalışır — her açılışta
HuggingFace'e bağlanmaz, model dosyalarını diskten okur.

Kullanım:
    python scripts/download_models.py
    python scripts/download_models.py --models minilm-multilingual labse
    python scripts/download_models.py --check          # sadece durum göster
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import MODELS, LOCAL_MODEL_DIR
from config.logger import get_logger

logger = get_logger("download")


def local_path(model_key: str) -> Path:
    """Bir modelin yerel klasör yolu."""
    return LOCAL_MODEL_DIR / model_key


def is_downloaded(model_key: str) -> bool:
    """Model yerel olarak mevcut mu?"""
    p = local_path(model_key)
    # SentenceTransformer klasörü en az bu dosyayı içerir
    return (p / "config.json").exists() or (p / "modules.json").exists()


def dir_size_mb(path: Path) -> float:
    """Klasör boyutu (MB)."""
    if not path.exists():
        return 0.0
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return total / 1024 / 1024


def download_one(model_key: str, force: bool = False) -> bool:
    """
    Tek bir modeli indirip yerel klasöre kaydeder.

    Returns:
        True → başarılı veya zaten mevcut
    """
    if model_key not in MODELS:
        logger.error(f"Bilinmeyen model: {model_key}")
        return False

    info = MODELS[model_key]
    hf_name = info["hf_name"]
    target = local_path(model_key)

    if is_downloaded(model_key) and not force:
        size = dir_size_mb(target)
        print(f"  [ATLA] {model_key:24} zaten mevcut ({size:.0f} MB)")
        return True

    if force and target.exists():
        shutil.rmtree(target)

    print(f"  [İNDİR] {model_key:24} {hf_name}")
    t0 = time.perf_counter()

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        logger.error("sentence-transformers kurulu değil.")
        return False

    try:
        # İndir (geçici cache'e) sonra yerel klasöre kaydet
        model = SentenceTransformer(hf_name, device="cpu")
        target.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(target))
        del model

        size = dir_size_mb(target)
        sec = time.perf_counter() - t0
        print(f"          → {size:.0f} MB, {sec:.0f}s")
        return True

    except Exception as exc:
        logger.error(f"{model_key} indirilemedi: {exc}")
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        return False


def show_status() -> None:
    """Tüm modellerin indirilme durumunu gösterir."""
    print(f"\n{'Model':<26} {'Durum':<12} {'Boyut':>10}  Tahmini RAM")
    print("-" * 68)

    total_size = 0.0
    n_ok = 0

    for key, info in MODELS.items():
        p = local_path(key)
        if is_downloaded(key):
            size = dir_size_mb(p)
            total_size += size
            n_ok += 1
            status, size_str = "İNDİRİLDİ", f"{size:>7.0f} MB"
        else:
            status, size_str = "eksik", "        —"

        print(f"{key:<26} {status:<12} {size_str}  "
              f"~{info.get('approx_ram_mb', 0)} MB  [{info.get('tier','?')}]")

    print("-" * 68)
    print(f"{n_ok}/{len(MODELS)} model hazır · toplam {total_size:.0f} MB disk")
    print(f"Konum: {LOCAL_MODEL_DIR}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Modelleri yerele indir")
    ap.add_argument("--models", nargs="+", default=None,
                    help=f"İndirilecek modeller. Mevcut: {list(MODELS)}")
    ap.add_argument("--force", action="store_true",
                    help="Mevcut olsa bile yeniden indir")
    ap.add_argument("--check", action="store_true",
                    help="Sadece durum göster, indirme")
    args = ap.parse_args()

    print(f"\n{'='*68}")
    print("  MODEL İNDİRİCİ — yerel çevrimdışı kullanım için")
    print(f"{'='*68}")

    if args.check:
        show_status()
        return

    keys = args.models or list(MODELS.keys())
    LOCAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{len(keys)} model işlenecek → {LOCAL_MODEL_DIR}\n")

    t0 = time.perf_counter()
    ok = sum(1 for k in keys if download_one(k, args.force))

    print(f"\n{'='*68}")
    print(f"  {ok}/{len(keys)} model hazır ({time.perf_counter()-t0:.0f}s)")
    print(f"{'='*68}")

    show_status()

    print("Artık sistem çevrimdışı çalışabilir.")
    print("config/settings.py içinde OFFLINE_MODE = True olduğundan emin olun.\n")


if __name__ == "__main__":
    main()