"""
LLM calling and robust JSON parsing helpers for generation tasks.
"""

from __future__ import annotations
from typing import List, Dict, Any, Optional, Union
import json
import re


def call_llm(
    messages: List[Dict[str, str]],
    sampling_params: Dict[str, Any],
    api_key: str,
    endpoint: str,
) -> str:
    """
    Call the hosted LLM endpoint with chat-style messages and return the raw text output.
    The function assumes the provider returns a structure where the generated text is present
    in the first choice. We keep parsing minimal here; upstream parsing helpers handle JSON.
    """
    import requests

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "input": {
            "messages": messages,
            "sampling_params": sampling_params,
        }
    }
    resp = requests.post(endpoint, headers=headers, json=payload, timeout=60)
    if resp.status_code != 200:
        raise RuntimeError(f"LLM API error: {resp.status_code} {resp.text}")

    data = resp.json()
    # Provider-specific: extract a single string from nested response
    try:
        return data["output"][0]["choices"]["tokens"]
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"Unexpected LLM response shape: {e}; payload keys: {list(data.keys())}")


def extract_json_object(text: str) -> Optional[Union[dict, list]]:
    """
    Extract a JSON object or array from a text that may contain extra pre/post content.
    - Tries to find the outermost {...} or [...] span.
    - Returns parsed Python object or None on failure.
    """
    if not text:
        return None

    # Prefer arrays first (common for lists of flashcards), then objects
    array_match = re.search(r"\[[\s\S]*\]", text)
    if array_match:
        candidate = array_match.group(0).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    obj_match = re.search(r"\{[\s\S]*\}", text)
    if obj_match:
        candidate = obj_match.group(0).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    return None


def generate_flashcard(context: str, query: str, api_key: str, endpoint: str) -> Dict[str, str]:
    """
    Generate a single flashcard (title + explanation) for a given query using provided context.
    Returns a dict with keys: title, explanation. On failure, returns an error-shaped dict.
    """
    system = (
        "You are an expert educator specializing in distilling complex topics into clear, "
        "memorable flashcards. Your output MUST be a single, clean JSON object with two keys: "
        "'title' and 'explanation'."
    )
    user = f"Using ONLY the following context: '''{context}''', create a flashcard for: '{query}'."

    raw = call_llm(
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        sampling_params={"temperature": 0.5, "max_tokens": 1024},
        api_key=api_key,
        endpoint=endpoint,
    )
    parsed = extract_json_object(raw)
    if isinstance(parsed, dict) and "title" in parsed and "explanation" in parsed:
        return {"title": parsed["title"], "explanation": parsed["explanation"]}
    return {"title": "Error", "explanation": "Failed to parse flashcard JSON from model output."}


def generate_sub_topics_for_pillars(
    pillars: List[str],
    summary: str,
    api_key: str,
    endpoint: str,
) -> Dict[str, List[str]]:
    """
    Ask the LLM to break down each pillar into 3–4 sub-topics.
    Returns a mapping {pillar: [sub-topics]}.
    """
    system = (
        "You are a curriculum designer. Break down each high-level topic into 3-4 specific sub-topics "
        "suitable for flashcards. Your output MUST be a clean JSON object mapping each pillar to a list of strings."
    )
    user = (
        f"Here is the overall document summary: '''{summary}'''.\n"
        f"Break down the following pillars into sub-topics:\n{pillars}"
    )

    raw = call_llm(
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        sampling_params={"temperature": 0.3, "max_tokens": 1024},
        api_key=api_key,
        endpoint=endpoint,
    )
    parsed = extract_json_object(raw)
    if isinstance(parsed, dict):
        clean = {k: v for k, v in parsed.items() if isinstance(v, list)}
        return clean
    return {p: [] for p in pillars}


def generate_flashcards_for_pillar(
    pillar: str,
    sub_queries: List[str],
    context_text: str,
    api_key: str,
    endpoint: str,
) -> List[Dict[str, str]]:
    """
    Generate multiple flashcards for a pillar by asking for a JSON array of objects.
    Each object must have {title, explanation}.
    """
    system = (
        "You are an expert educator. Return ONLY a JSON array of flashcards. "
        "Each flashcard is an object with 'title' and 'explanation' (2-3 sentences). "
        "No extra text before or after the array."
    )
    topics_lines = "\n".join(f"- {q}" for q in sub_queries) if sub_queries else "- core concepts"
    user = (
        f"Using ONLY this context: '''{context_text}''', generate flashcards for the topics under '{pillar}':\n"
        f"{topics_lines}"
    )

    raw = call_llm(
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        sampling_params={"temperature": 0.5, "max_tokens": 2048},
        api_key=api_key,
        endpoint=endpoint,
    )
    parsed = extract_json_object(raw)
    results: List[Dict[str, str]] = []
    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict) and "title" in item and "explanation" in item:
                results.append({"title": item["title"], "explanation": item["explanation"]})
    return results
