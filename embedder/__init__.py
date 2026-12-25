"""
embedder/__init__.py
====================
Embedding katmanı — HuggingFace modelleri + kendi Word2Vec modelim.
"""

from embedder.model import Embedder
from embedder.factory import get_embedder, all_model_keys, model_info, CUSTOM_KEY

__all__ = [
    "Embedder",
    "get_embedder",
    "all_model_keys",
    "model_info",
    "CUSTOM_KEY",
]