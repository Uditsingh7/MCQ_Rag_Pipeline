"""
PDF ingestion using 'unstructured' to partition elements.
"""

from __future__ import annotations
from typing import List, Any

def partition_pdf_elements(pdf_path: str | "Path") -> List[Any]:
    """
    Partition the PDF into elements using unstructured.partition.pdf.
    Notes:
    - include_page_breaks=False (to keep content-only elements)
    - Returns a list of element objects; caller is responsible for reading .text and metadata.
    """
    from unstructured.partition.pdf import partition_pdf
    elements = partition_pdf(filename=str(pdf_path), include_page_breaks=False)
    return elements
