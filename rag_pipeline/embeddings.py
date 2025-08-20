"""
Embedding utilities: model loading and batch encoding.
"""

from __future__ import annotations
from typing import List
import numpy as np


def load_embedder(model_name: str):
    """
    Load a SentenceTransformer embedding model.
    Keep this small and side-effect free so we can mock in tests.
    """
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


def embed_texts(texts: List[str], model, show_progress: bool = True) -> np.ndarray:
    """
    Embed a list of texts into a 2D float32 numpy array.
    """
    embeddings = model.encode(texts, show_progress_bar=show_progress)
    return np.asarray(embeddings, dtype="float32")
