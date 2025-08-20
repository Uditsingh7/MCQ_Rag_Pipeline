"""
Heading detection and text chunking utilities.
"""

from __future__ import annotations
from typing import List, Dict, Any, Callable
import re
from difflib import get_close_matches

def load_heading_classifier(model_name: str):
    """
    Load a zero-shot classifier for heading detection.
    Returns a callable compatible with the notebook's usage.
    """
    from transformers import pipeline
    return pipeline("zero-shot-classification", model=model_name)

def normalize_heading(text: str) -> str:
    """
    Normalize a heading by trimming, removing leading numeric prefixes, and title-casing.
    """
    text = text.strip()
    text = re.sub(r'^\d+\.?\d*\s*', '', text)
    return text.title()

def is_heading(text: str, classifier, threshold: float) -> bool:
    """
    Use zero-shot classification to decide if a text span is a section heading.
    """
    result = classifier(text[:250], candidate_labels=["section heading", "paragraph content"])
    return result["labels"][0] == "section heading" and result["scores"] > threshold

def _ensure_nltk_punkt():
    """Ensure nltk punkt is available."""
    import nltk
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")

def smart_chunk_text(text: str, max_tokens: int = 200) -> List[str]:
    """
    Split long narrative text into sentence-aware chunks based on a word-count heuristic.
    """
    _ensure_nltk_punkt()
    from nltk.tokenize import sent_tokenize

    sentences = sent_tokenize(text)
    chunks: List[str] = []
    current: List[str] = []
    count = 0
    for sent in sentences:
        n = len(sent.split())
        if count + n > max_tokens and current:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.append(sent)
        count += n
    if current:
        chunks.append(" ".join(current))
    return chunks

def create_structured_chunks(
    elements: List[Any],
    classifier,
    threshold: float,
    max_tokens: int
) -> List[Dict[str, Any]]:
    """
    Walk partitioned elements, detect headings, and produce structured narrative chunks.
    Output schema:
    - parent_section: str
    - text: str
    - source_page: int | None
    """
    structured_chunks: List[Dict[str, Any]] = []
    current_heading: str = "Introduction"
    normalized_headings: List[str] = []

    for el in elements:
        text = getattr(el, "text", None)
        if not text or len(text.strip()) < 5:
            continue
        text = text.strip()

        if is_heading(text, classifier, threshold):
            new_heading = normalize_heading(text)
            match = get_close_matches(new_heading, normalized_headings, n=1, cutoff=0.85)
            if match:
                current_heading = match[0]
            else:
                current_heading = new_heading
                normalized_headings.append(new_heading)
            continue

        if type(el).__name__ == "NarrativeText" and len(text.split()) > 20:
            for chunk in smart_chunk_text(text, max_tokens=max_tokens):
                meta = getattr(el, "metadata", None)
                page = None
                if meta and hasattr(meta, "to_dict"):
                    page = meta.to_dict().get("page_number", None)
                structured_chunks.append({
                    "parent_section": current_heading,
                    "text": chunk,
                    "source_page": page,
                })

    return structured_chunks
