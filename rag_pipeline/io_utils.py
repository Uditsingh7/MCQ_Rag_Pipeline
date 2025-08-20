"""
Lightweight IO utilities and path helpers.
"""

from __future__ import annotations
from pathlib import Path
import json

def ensure_dir(path: Path) -> None:
    """
    Ensure a directory exists (create parents if needed).
    If 'path' points to a file, ensure its parent exists.
    """
    directory = path if path.suffix == "" else path.parent
    directory.mkdir(parents=True, exist_ok=True)

def write_json(obj, path: Path) -> None:
    """Write a Python object as pretty JSON to path."""
    ensure_dir(path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def read_json(path: Path):
    """Read JSON file from path."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def write_text(text: str, path: Path) -> None:
    """Write plain text to path."""
    ensure_dir(path)
    with path.open("w", encoding="utf-8") as f:
        f.write(text)

def read_text(path: Path) -> str:
    """Read plain text from path."""
    with path.open("r", encoding="utf-8") as f:
        return f.read()
