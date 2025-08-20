import os
from pathlib import Path

from rag_pipeline.ingestion import partition_pdf_elements
from rag_pipeline.chunking import (
    load_heading_classifier,
    create_structured_chunks,
)
from rag_pipeline import config


def test_chunking_produces_structured_chunks():
    pdf_path = config.PDF_PATH
    assert Path(pdf_path).exists(), f"Missing input PDF at {pdf_path}. Place a PDF in data/input/."

    elements = partition_pdf_elements(str(pdf_path))
    assert isinstance(elements, list) and len(elements) > 0, "PDF partition produced no elements."

    clf = load_heading_classifier(config.HEADING_MODEL)
    chunks = create_structured_chunks(
        elements,
        classifier=clf,
        threshold=config.HEADING_THRESHOLD,
        max_tokens=config.MAX_TOKENS_PER_CHUNK,
    )

    assert isinstance(chunks, list), "Chunks should be a list."
    assert len(chunks) > 0, "No narrative chunks produced; check PDF content."
    sample = chunks[0]
    assert set(sample.keys()) >= {"parent_section", "text", "source_page"}, "Chunk schema mismatch."
    assert isinstance(sample["text"], str) and len(sample["text"]) > 0, "Empty chunk text."
