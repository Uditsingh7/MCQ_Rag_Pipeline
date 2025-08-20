"""
Clustering to derive document 'pillars' plus LLM-assisted summarization.
"""

from __future__ import annotations
from typing import List, Dict, Any
import numpy as np


def cluster_embeddings(embeddings: np.ndarray, n_clusters_cap: int, random_state: int = 42) -> np.ndarray:
    """
    KMeans cluster the embedding matrix into up to n_clusters_cap clusters.
    Returns a label per embedding row.
    """
    from sklearn.cluster import KMeans

    n = embeddings.shape[0]
    k = min(max(1, n), n_clusters_cap)
    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init="auto")
    labels = kmeans.fit_predict(embeddings)
    return labels


def group_texts_by_labels(texts: List[str], labels: np.ndarray) -> List[List[str]]:
    """
    Group texts into cluster buckets based on labels.
    """
    k = int(labels.max()) + 1 if len(labels) else 0
    groups: List[List[str]] = [[] for _ in range(k)]
    for t, lab in zip(texts, labels):
        groups[int(lab)].append(t)
    return groups


def summarize_clusters(
    cluster_texts: List[List[str]],
    api_key: str,
    endpoint: str,
    max_snippets_per_cluster: int = 10,
) -> List[str]:
    """
    Summarize each cluster via the LLM; returns a list of cluster summaries.
    """
    from .llm import call_llm

    summaries: List[str] = []
    system = "You are a concise academic summarizer. Provide a one-paragraph summary of the key points from this grouped content."

    for group in cluster_texts:
        if not group:
            summaries.append("")
            continue
        context = "\n\n".join(group[:max_snippets_per_cluster])
        user = f"Here is a group of excerpts: '''{context}'''. Summarize the key themes."
        raw = call_llm(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            sampling_params={"temperature": 0.0, "max_tokens": 512},
            api_key=api_key,
            endpoint=endpoint,
        )
        summaries.append(raw)
    return summaries


def generate_pillars_from_summary(super_summary: str, api_key: str, endpoint: str) -> List[str]:
    """
    Ask the LLM to extract 4–5 high-level 'pillars' as a JSON list of strings.
    """
    from .llm import call_llm, extract_json_object

    system = (
        "You are an expert JSON extractor. Respond ONLY with a single JSON array of 4-5 topic strings. "
        "No preamble or extra text."
    )
    user = f"Summary: '''{super_summary}'''. Extract 4-5 key topics as a JSON list."
    raw = call_llm(
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        sampling_params={"temperature": 0.0, "max_tokens": 1024},
        api_key=api_key,
        endpoint=endpoint,
    )
    parsed = extract_json_object(raw)
    if isinstance(parsed, list) and all(isinstance(p, str) for p in parsed):
        return parsed
    return []


def write_super_summary(text: str, path) -> None:
    """
    Write the super summary to a given path.
    """
    from pathlib import Path
    from .io_utils import write_text

    write_text(text, Path(path))


def read_super_summary(path) -> str:
    """
    Read the super summary from a given path.
    """
    from pathlib import Path
    from .io_utils import read_text

    return read_text(Path(path))
