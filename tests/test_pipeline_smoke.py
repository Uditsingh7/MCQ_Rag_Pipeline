from pathlib import Path
import types

from rag_pipeline import config
from rag_pipeline.pipeline import run

# We'll stub LLM-dependent functions by monkeypatching inside the test.
# This avoids real API calls and keeps the test fast and reliable.


def test_pipeline_smoke_without_llm(monkeypatch):
    # Preconditions
    pdf_path = config.PDF_PATH
    assert Path(pdf_path).exists(), f"Missing input PDF at {pdf_path}."

    # Stub LLM-dependent functions to return deterministic outputs
    from rag_pipeline import llm
    from rag_pipeline import clustering

    def fake_call_llm(messages, sampling_params, api_key, endpoint) -> str:
        # Return a simple JSON to satisfy extractors
        text = str(messages[-1]["content"])
        if "Extract 4-5 key topics" in text:
            return '["Overview","Mechanism","Security","Network","Economics"]'
        if "Break down the following pillars" in text:
            return '{"Overview":["Intro","Background"],"Mechanism":["Transactions","Blocks"],"Security":["Proof of Work"],"Network":["P2P"],"Economics":["Incentives"]}'
        # For summaries or flashcards, return minimal valid JSON/list
        if "generate flashcards" in text.lower():
            return '[{"title":"Concept","explanation":"A brief explanation."}]'
        return "Summary content."

    def fake_extract_json_object(text: str):
        import json
        try:
            return json.loads(text)
        except Exception:
            return None

    def fake_summarize_clusters(cluster_texts, api_key, endpoint, max_snippets_per_cluster=10):
        return [f"Summary {i+1}" for i in range(len(cluster_texts))]

    monkeypatch.setattr(llm, "call_llm", fake_call_llm)
    monkeypatch.setattr(llm, "extract_json_object", fake_extract_json_object)
    monkeypatch.setattr(clustering, "summarize_clusters", fake_summarize_clusters)

    # Run the pipeline end-to-end
    summary = run(
        pdf_path=str(pdf_path),
        work_dir=str(config.DATA_ROOT),
        force_recreate=True,  # ensure deterministic rebuild
    )

    # Validate outputs
    assert "output_path" in summary
    out_path = Path(summary["output_path"])
    assert out_path.exists(), "Final flashcards JSON not created."

    # Quick sanity
    assert summary["num_chunks"] > 0
    assert summary["num_pillars"] > 0
    assert summary["num_flashcards"] >= 0
