"""
embedder/model.py
==================
Multilingual embedding modellerini tek arayüzle yöneten sınıf.

Yükleme sırası:
    1. Yerel klasör (models/hf/<key>/)  ← tercih edilen, çevrimdışı
    2. HuggingFace (OFFLINE_MODE=False ise)

Bellek yönetimi:
    unload() modeli bellekten tamamen atar. Ağır modeller
    sırayla yüklenip boşaltıldığı için bu kritik.
"""

from __future__ import annotations

import gc

import numpy as np
from tqdm import tqdm

from config.settings import (
    MODELS, DEVICE, EMBEDDING_BATCH_SIZE,
    LOCAL_MODEL_DIR, OFFLINE_MODE,
)
from config.logger import get_logger

logger = get_logger(__name__)


class Embedder:
    """
    Tek bir multilingual embedding modelini yönetir.

    Args:
        model_key: MODELS sözlüğündeki anahtar
        device:    "cpu" | "cuda" | "mps"
    """

    def __init__(self, model_key: str, device: str | None = None) -> None:
        if model_key not in MODELS:
            raise ValueError(
                f"Bilinmeyen model: '{model_key}'. Geçerli: {list(MODELS)}"
            )
        self._key = model_key
        self._cfg = MODELS[model_key]
        self._device = device or DEVICE
        self._model = None
        self._source = ""      # "yerel" | "hf"

    # ── Yükleme ───────────────────────────────────────────────────────────────

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "sentence-transformers yüklü değil.\n"
                "  pip install sentence-transformers"
            ) from e

        local = LOCAL_MODEL_DIR / self._key
        has_local = (local / "config.json").exists() or \
                    (local / "modules.json").exists()

        if has_local:
            logger.info(f"Model yükleniyor (yerel): {self._key}")
            self._model = SentenceTransformer(str(local), device=self._device)
            self._source = "yerel"
        elif OFFLINE_MODE:
            raise FileNotFoundError(
                f"Model yerel olarak bulunamadı: {local}\n"
                f"Şunu çalıştırın:\n"
                f"  python scripts/download_models.py --models {self._key}\n"
                f"veya config/settings.py içinde OFFLINE_MODE = False yapın."
            )
        else:
            hf = self._cfg["hf_name"]
            logger.info(f"Model yükleniyor (HuggingFace): {hf}")
            self._model = SentenceTransformer(hf, device=self._device)
            self._source = "hf"

        logger.info(f"[{self._key}] hazır — dim={self.dim}, kaynak={self._source}")

    # ── Özellikler ────────────────────────────────────────────────────────────

    @property
    def key(self) -> str:
        return self._key

    @property
    def dim(self) -> int:
        return self._cfg["dim"]

    @property
    def hf_name(self) -> str:
        return self._cfg["hf_name"]

    @property
    def tier(self) -> str:
        """"light" → birlikte yüklenebilir · "heavy" → sırayla"""
        return self._cfg.get("tier", "heavy")

    @property
    def approx_ram_mb(self) -> int:
        return self._cfg.get("approx_ram_mb", 1000)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def source(self) -> str:
        return self._source

    # ── Encode ────────────────────────────────────────────────────────────────

    def encode_query(self, text: str) -> np.ndarray:
        """Kullanıcı sorgusu / aranacak ürün metni → vektör."""
        self._ensure_loaded()
        prefix = self._cfg["prefix_query"] if self._cfg["use_prefix"] else ""
        vec = self._model.encode(
            prefix + text,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return vec.astype(np.float32)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        """
        Birden fazla sorguyu tek çağrıda encode eder.

        Parça bazlı aramada 7 parçayı ayrı ayrı çağırmak yerine
        toplu göndermek 3-4x hızlıdır.
        """
        self._ensure_loaded()
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        prefix = self._cfg["prefix_query"] if self._cfg["use_prefix"] else ""
        vecs = self._model.encode(
            [prefix + t for t in texts],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
            batch_size=min(len(texts), 32),
        )
        return vecs.astype(np.float32)

    def encode_passages(
        self,
        texts: list[str],
        batch_size: int | None = None,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Ürün metinleri (passage mode) toplu encode."""
        self._ensure_loaded()
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)

        prefix = self._cfg["prefix_passage"] if self._cfg["use_prefix"] else ""
        prefixed = [prefix + t for t in texts]
        bs = batch_size or EMBEDDING_BATCH_SIZE

        all_vecs: list[np.ndarray] = []
        for i in tqdm(range(0, len(prefixed), bs),
                      desc=f"Embedding [{self._key}]",
                      disable=not show_progress or len(prefixed) < 100):
            batch = prefixed[i: i + bs]
            vecs = self._model.encode(
                batch,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            all_vecs.append(vecs.astype(np.float32))

        return np.vstack(all_vecs)

    # ── Bellek ────────────────────────────────────────────────────────────────

    def unload(self) -> None:
        """
        Modeli bellekten tamamen atar.

        Ağır modeller sırayla yüklendiği için her aramadan sonra
        çağrılması gerekir — yoksa RAM birikir.
        """
        if self._model is None:
            return
        self._model = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        logger.debug(f"[{self._key}] bellekten boşaltıldı")