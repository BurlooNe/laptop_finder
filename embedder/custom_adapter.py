"""
embedder/custom_adapter.py
===========================
CustomWord2Vec'i Embedder arayüzüne uyarlar.

Böylece kendi modelin de HuggingFace modelleriyle tamamen
aynı şekilde kullanılabilir — index oluşturma, arama ve
raporlama kodunda hiçbir değişiklik gerekmez.
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np

from config.logger import get_logger
from config.settings import PATHS, CUSTOM_MODEL_RAM_MB, CUSTOM_MODEL_TIER
from embedder.custom_word2vec import CustomWord2Vec

logger = get_logger(__name__)


class CustomEmbedder:
    """Embedder ile aynı arayüzü sunar (encode_query / encode_passages)."""

    KEY = "custom-word2vec"

    def __init__(self, model_dir: str | Path | None = None) -> None:
        self._dir = Path(model_dir) if model_dir else (
            PATHS.get("models_dir", Path("models")) / "custom_w2v"
        )
        self._model: CustomWord2Vec | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if not (self._dir / "config.json").exists():
            raise FileNotFoundError(
                f"Kendi model eğitilmemiş: {self._dir}\n"
                "Arayüzde Modeller → 'Kendi Modelimi Eğit' deyin,\n"
                "veya:  python scripts/train_custom_model.py"
            )
        self._model = CustomWord2Vec.load(self._dir)

    # ── Özellikler ────────────────────────────────────────────────────────────

    @property
    def key(self) -> str:
        return self.KEY

    @property
    def hf_name(self) -> str:
        return "custom/skipgram-word2vec"

    @property
    def dim(self) -> int:
        self._ensure_loaded()
        return self._model.dim

    @property
    def tier(self) -> str:
        return CUSTOM_MODEL_TIER

    @property
    def approx_ram_mb(self) -> int:
        return CUSTOM_MODEL_RAM_MB

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def source(self) -> str:
        return "yerel"

    # ── Encode ────────────────────────────────────────────────────────────────

    def encode_query(self, text: str) -> np.ndarray:
        self._ensure_loaded()
        return self._model.encode(text)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        """Toplu sorgu encode — HF modelleriyle aynı arayüz."""
        self._ensure_loaded()
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        return self._model.encode_batch(texts)

    def encode_passages(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> np.ndarray:
        self._ensure_loaded()
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        return self._model.encode_batch(texts)

    # ── Bellek ────────────────────────────────────────────────────────────────

    def unload(self) -> None:
        if self._model is None:
            return
        self._model = None
        gc.collect()
        logger.debug("[custom-word2vec] bellekten boşaltıldı")

    @property
    def inner(self) -> CustomWord2Vec:
        """Alt modele doğrudan erişim (most_similar, analogy için)."""
        self._ensure_loaded()
        return self._model