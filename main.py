"""
Minimal entry point for the RAG microlearning pipeline.
"""

from rag_pipeline import config
from rag_pipeline.pipeline import run


def main():
    # Resolve PDF path from config
    pdf_path = str(config.PDF_PATH)

    # Execute pipeline
    summary = run(
        pdf_path=pdf_path,
        work_dir=str(config.DATA_ROOT),
        force_recreate=config.FORCE_RECREATE_INDEX,
    )

    # Basic status output
    print("\n=== Pipeline Completed ===")
    for k, v in summary.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
