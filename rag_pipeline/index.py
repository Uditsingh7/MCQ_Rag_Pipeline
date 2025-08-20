"""
Index creation, persistence, and chunk storage.
"""

from __future__ import annotations
from typing import List, Dict, Any
import os
import pickle
import numpy as np


def create_faiss_index(embeddings: np.ndarray):
    """
    Create a simple L2 FAISS index from embeddings.
    """
    import faiss
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index


def save_faiss_index(index, path) -> None:
    """
    Persist FAISS index to disk.
    """
    from pathlib import Path
    import faiss

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))


def load_faiss_index(path):
    """
    Load FAISS index from disk.
    """
    import faiss
    return faiss.read_index(str(path))


def save_chunks(chunks: List[Dict[str, Any]], path) -> None:
    """
    Persist chunks (list of dict) via pickle.
    """
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(chunks, f)


def load_chunks(path) -> List[Dict[str, Any]]:
    """
    Load chunks from pickle.
    """
    from pathlib import Path

    path = Path(path)
    with path.open("rb") as f:
        return pickle.load(f)


def create_and_save_index(
    chunks_with_meta: List[Dict[str, Any]],
    index_path: str,
    chunks_path: str,
    model,
    force_recreate: bool = False,
    show_progress: bool = True,
):
    """
    Build embeddings for chunk texts, create a FAISS index, and save both index and chunks.
    If index exists and force_recreate=False, load and return the existing index.
    """
    from pathlib import Path
    from .embeddings import embed_texts

    index_path = Path(index_path)
    chunks_path = Path(chunks_path)

    if index_path.exists() and not force_recreate:
        # Load existing index
        return load_faiss_index(index_path)

    texts = [c["text"] for c in chunks_with_meta]
    embeddings = embed_texts(texts, model, show_progress=show_progress)
    index = create_faiss_index(embeddings)

    # Save artifacts
    index_path.parent.mkdir(parents=True, exist_ok=True)
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    save_faiss_index(index, index_path)
    save_chunks(chunks_with_meta, chunks_path)

    return index
