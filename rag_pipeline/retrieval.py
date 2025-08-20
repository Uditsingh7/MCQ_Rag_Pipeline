"""
Semantic retrieval with FAISS + cosine re-ranking.
"""

from __future__ import annotations
from typing import List, Dict, Any
import numpy as np


def retrieve_and_rerank_context(
    query: str,
    index,
    chunks: List[Dict[str, Any]],
    model,
    top_k: int = 10,
    final_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    Retrieve top_k candidates from FAISS using the query embedding, then
    re-rank them by cosine similarity using the same embedding model.
    Returns the top 'final_k' chunk dicts.
    """
    from sklearn.metrics.pairwise import cosine_similarity

    # 1) Encode query
    query_vec = model.encode([query])
    query_vec32 = np.asarray(query_vec, dtype="float32")

    # 2) FAISS search
    distances, indices = index.search(query_vec32, k=top_k)
    candidate_chunks = [chunks[i] for i in indices[0]]

    # 3) Re-rank by cosine similarity
    texts = [c["text"] for c in candidate_chunks]
    cand_vecs = model.encode(texts)
    sims = cosine_similarity(query_vec, cand_vecs)

    reranked = sorted(zip(candidate_chunks, sims), key=lambda x: x[1], reverse=True)
    return [c for c, _ in reranked[:final_k]]


def build_context_from_chunks(chunks: List[Dict[str, Any]]) -> str:
    """
    Concatenate chunk texts into a single context block with separators.
    """
    parts = [c["text"] for c in chunks]
    return "\n\n---\n\n".join(parts)
