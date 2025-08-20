"""
End-to-end orchestration of the RAG microlearning pipeline.
"""

from __future__ import annotations
from typing import Dict, Any, List

from . import config
from .io_utils import ensure_dir, write_json
from .ingestion import partition_pdf_elements
from .chunking import load_heading_classifier, create_structured_chunks
from .embeddings import load_embedder, embed_texts
from .index import create_and_save_index, load_chunks
from .retrieval import retrieve_and_rerank_context, build_context_from_chunks
from .clustering import (
    cluster_embeddings,
    group_texts_by_labels,
    summarize_clusters,
    generate_pillars_from_summary,
    write_super_summary,
)
from .llm import generate_sub_topics_for_pillars, generate_flashcards_for_pillar


def run(pdf_path: str, work_dir: str, force_recreate: bool = False) -> Dict[str, Any]:
    """
    Execute the full pipeline:
      1) Ingest PDF -> elements
      2) Heading detection + chunking -> structured chunks
      3) Embed + FAISS index -> saved artifacts
      4) Cluster + LLM summarize -> super summary
      5) Pillar extraction -> list of pillars
      6) Sub-topic generation -> {pillar: [topics]}
      7) For each pillar: retrieve context + generate flashcards
      8) Save final flashcards JSON
    Returns a summary dict with artifact paths and counts.
    """
    from pathlib import Path

    # Prepare directories
    root = Path(work_dir)
    ensure_dir(config.INDEX_DIR)
    ensure_dir(config.OUTPUT_DIR)

    # 1) Ingest
    elements = partition_pdf_elements(pdf_path)

    # 2) Chunking
    classifier = load_heading_classifier(config.HEADING_MODEL)
    chunks = create_structured_chunks(
        elements,
        classifier=classifier,
        threshold=config.HEADING_THRESHOLD,
        max_tokens=config.MAX_TOKENS_PER_CHUNK,
    )

    # 3) Embeddings + Index
    model = load_embedder(config.MODEL_EMBEDDER)
    index_path = config.path_for_index(Path(pdf_path).name)
    chunks_path = config.path_for_chunks(Path(pdf_path).name)
    index = create_and_save_index(
        chunks_with_meta=chunks,
        index_path=index_path,
        chunks_path=chunks_path,
        model=model,
        force_recreate=force_recreate or config.FORCE_RECREATE_INDEX,
    )

    # 4) Cluster + summarize
    texts = [c["text"] for c in chunks]
    emb = embed_texts(texts, model)
    labels = cluster_embeddings(emb, n_clusters_cap=config.CLUSTER_MAX, random_state=config.RANDOM_STATE)
    clusters = group_texts_by_labels(texts, labels)
    cluster_summaries = summarize_clusters(
        clusters,
        api_key=config.RUNPOD_API_KEY,
        endpoint=config.RUNPOD_ENDPOINT,
    )
    super_summary = "\n\n".join(cluster_summaries)
    super_summary_path = config.path_for_super_summary()
    write_super_summary(super_summary, super_summary_path)

    # 5) Pillars
    pillars = generate_pillars_from_summary(
        super_summary,
        api_key=config.RUNPOD_API_KEY,
        endpoint=config.RUNPOD_ENDPOINT,
    )

    # 6) Sub-topics map
    sub_topics_map = generate_sub_topics_for_pillars(
        pillars=pillars,
        summary=super_summary,
        api_key=config.RUNPOD_API_KEY,
        endpoint=config.RUNPOD_ENDPOINT,
    )

    # 7) For each pillar: retrieve + generate flashcards
    all_flashcards: List[dict] = []
    for pillar in pillars:
        retrieved = retrieve_and_rerank_context(
            query=pillar,
            index=index,
            chunks=chunks,
            model=model,
            top_k=config.RETRIEVAL_TOP_K,
            final_k=config.RERANK_FINAL_K,
        )
        context_text = build_context_from_chunks(retrieved)
        sub_queries = sub_topics_map.get(pillar, [])
        pillar_cards = generate_flashcards_for_pillar(
            pillar=pillar,
            sub_queries=sub_queries,
            context_text=context_text,
            api_key=config.RUNPOD_API_KEY,
            endpoint=config.RUNPOD_ENDPOINT,
        )
        for card in pillar_cards:
            all_flashcards.append({"pillar": pillar, "flashcard": card})

    # 8) Save final JSON
    output_path = config.path_for_output_flashcards()
    write_json(all_flashcards, output_path)

    return {
        "pdf": str(pdf_path),
        "index_path": str(index_path),
        "chunks_path": str(chunks_path),
        "super_summary_path": str(super_summary_path),
        "output_path": str(output_path),
        "num_chunks": len(chunks),
        "num_pillars": len(pillars),
        "num_flashcards": len(all_flashcards),
    }
