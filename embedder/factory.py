"""
embedder/factory.py
====================
Model anahtarına göre doğru embedder'ı döner.

HuggingFace modelleri ve kendi Word2Vec modelim aynı arayüzü
paylaştığı için çağıran kod ikisini ayırt etmez.
"""

from __future__ import annotations

from config.settings import MODELS, CUSTOM_MODEL_RAM_MB, CUSTOM_MODEL_TIER
from config.logger import get_logger

logger = get_logger(__name__)

# Kendi modelim için ayrılmış anahtar
CUSTOM_KEY = "custom-word2vec"


def all_model_keys(include_custom: bool = True) -> list[str]:
    """Kullanılabilir tüm model anahtarları."""
    keys = list(MODELS.keys())
    if include_custom:
        keys.append(CUSTOM_KEY)
    return keys


def model_info(key: str) -> dict:
    """
    Model hakkında bilgi döner (arayüzde göstermek için).

    Returns:
        {"hf_name", "dim", "note", "tier", "approx_ram_mb", "is_custom"}
    """
    if key == CUSTOM_KEY:
        # Eğitilmiş modelin gerçek boyutunu oku
        dim = 128
        try:
            import json
            from config.settings import PATHS
            cfg = PATHS["models_dir"] / "custom_w2v" / "config.json"
            if cfg.exists():
                dim = json.loads(cfg.read_text("utf-8")).get("dim", 128)
        except Exception:
            pass

        return {
            "hf_name": "custom/skipgram-word2vec",
            "dim": dim,
            "note": "Kendi modelim — sıfırdan Skip-gram (Word2Vec)",
            "tier": CUSTOM_MODEL_TIER,
            "approx_ram_mb": CUSTOM_MODEL_RAM_MB,
            "is_custom": True,
        }

    info = dict(MODELS.get(key, {}))
    info["is_custom"] = False
    return info


def get_embedder(key: str, device: str | None = None):
    """
    Args:
        key: MODELS anahtarı veya "custom-word2vec"

    Returns:
        Embedder veya CustomEmbedder (aynı arayüz)
    """
    if key == CUSTOM_KEY:
        from embedder.custom_adapter import CustomEmbedder
        return CustomEmbedder()

    if key not in MODELS:
        raise ValueError(
            f"Bilinmeyen model: '{key}'. Geçerli: {all_model_keys()}"
        )

    from embedder.model import Embedder
    return Embedder(key, device=device)