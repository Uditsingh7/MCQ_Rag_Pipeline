from pathlib import Path

from rag_pipeline import config
from rag_pipeline.ingestion import partition_pdf_elements
from rag_pipeline.chunking import load_heading_classifier, create_structured_chunks
from rag_pipeline.embeddings import load_embedder
from rag_pipeline.index import create_and_save_index
from rag_pipeline.retrieval import retrieve_and_rerank_context


def test_retrieval_returns_results():
    pdf_path = config.PDF_PATH
    assert Path(pdf_path).exists(), f"Missing input PDF at {pdf_path}."

    # Build chunks
    elements = partition_pdf_elements(str(pdf_path))
    clf = load_heading_classifier(config.HEADING_MODEL)
    chunks = create_structured_chunks(
        elements,
        classifier=clf,
        threshold=config.HEADING_THRESHOLD,
        max_tokens=config.MAX_TOKENS_PER_CHUNK,
    )
    assert len(chunks) > 0, "No chunks to index."

    # Build or load index
    model = load_embedder(config.MODEL_EMBEDDER)
    index_path = config.path_for_index(Path(pdf_path).name)
    chunks_path = config.path_for_chunks(Path(pdf_path).name)
    index = create_and_save_index(
        chunks_with_meta=chunks,
        index_path=index_path,
        chunks_path=chunks_path,
        model=model,
        force_recreate=True,  # ensure fresh index for the test
    )

    # Query using a simple topic (use file name as proxy)
    query = Path(pdf_path).stem.replace("_", " ")
    results = retrieve_and_rerank_context(
        query=query,
        index=index,
        chunks=chunks,
        model=model,
        top_k=config.RETRIEVAL_TOP_K,
        final_k=config.RERANK_FINAL_K,
    )

    assert isinstance(results, list)
    assert 0 < len(results) <= config.RERANK_FINAL_K
    assert all("text" in r for r in results)
