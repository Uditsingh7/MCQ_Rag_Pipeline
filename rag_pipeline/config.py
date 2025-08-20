"""
Central configuration for the RAG pipeline.

Design goals:
- Simple constants for defaults.
- Environment variable overrides for secrets and some runtime switches.
- No heavy config loaders; keep it minimal and explicit.
"""

import os
from pathlib import Path

# Base directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
INPUT_DIR = DATA_ROOT / "input"
INTERMEDIATE_DIR = DATA_ROOT / "intermediate"
INDEX_DIR = INTERMEDIATE_DIR / "indexes"
OUTPUT_DIR = DATA_ROOT / "output"

# Default input document
PDF_BASENAME = os.getenv("PDF_BASENAME", "bitcoin_whitepaper.pdf")
PDF_PATH = INPUT_DIR / PDF_BASENAME

# Models and processing parameters
MODEL_EMBEDDER = os.getenv("MODEL_EMBEDDER", "all-MiniLM-L6-v2")
HEADING_MODEL = os.getenv("HEADING_MODEL", "facebook/bart-large-mnli")
HEADING_THRESHOLD = float(os.getenv("HEADING_THRESHOLD", "0.85"))
MAX_TOKENS_PER_CHUNK = int(os.getenv("MAX_TOKENS_PER_CHUNK", "200"))

# Retrieval parameters
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "10"))
RERANK_FINAL_K = int(os.getenv("RERANK_FINAL_K", "5"))

# Clustering parameters
CLUSTER_MAX = int(os.getenv("CLUSTER_MAX", "5"))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))

# LLM / API configuration
RUNPOD_API_KEY = os.getenv("RUNPOD_API_KEY", "")
RUNPOD_ENDPOINT = os.getenv("RUNPOD_ENDPOINT", "")

# Indexing flags
FORCE_RECREATE_INDEX = os.getenv("FORCE_RECREATE_INDEX", "false").lower() == "true"

def path_for_index(basename: str) -> Path:
    """Return the FAISS index path for a given PDF basename."""
    return INDEX_DIR / f"{basename}.index"

def path_for_chunks(basename: str) -> Path:
    """Return the chunks pickle path for a given PDF basename."""
    return INDEX_DIR / f"{basename}.chunks.pkl"

def path_for_super_summary() -> Path:
    """Return the path for the super summary text file."""
    return INDEX_DIR / "super_summary.txt"

def path_for_output_flashcards() -> Path:
    """Return the path for the final flashcards JSON."""
    return OUTPUT_DIR / "final_flashcards_by_pillar.json"
