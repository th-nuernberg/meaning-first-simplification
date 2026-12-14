"""
Run new LLM simplification generations on the benchmark dataset.

Mirrors the ChatOpenAI pattern from App/llm-api/src/main.py.
Implements crash-safe checkpointing: skips source_ids already in output file.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from tqdm import tqdm

from src.config import LLM_API_KEY, LLM_BASE_URL, PROMPTS_DIR


def _load_prompt_template(prompt_file: str = "simplification_simple.md") -> str:
    path = PROMPTS_DIR / prompt_file
    return path.read_text(encoding="utf-8")


def _fill_prompt(template: str, content: str) -> str:
    return template.replace("{{content}}", content)


def _load_checkpoint(output_path: Path) -> dict[int, dict]:
    """Load already-completed records from output file (for resume)."""
    if not output_path.exists():
        return {}
    with open(output_path, encoding="utf-8") as f:
        records = json.load(f)
    return {r["source_id"]: r for r in records}


def _save_checkpoint(output_path: Path, records: list[dict]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def run_generation(
    source_records: list[dict[str, Any]],
    model_id: str,
    model_slug: str,
    output_path: str | Path,
    prompt_file: str = "simplification_simple.md",
    max_tokens: int = 1024,
    temperature: float = 0.7,
    api_key: str | None = None,
    base_url: str | None = None,
    checkpoint_every: int = 10,
) -> list[dict[str, Any]]:
    """
    Generate simplifications for all source_records using the specified LLM.

    Args:
        source_records: list of dicts with at least 'source_id' and 'source_text'
        model_id: LLM model identifier (e.g. 'meta-llama/Llama-3.3-70B-Instruct')
        model_slug: short slug for output file naming
        output_path: where to save results (JSON)
        prompt_file: which prompt template to use (from prompts/ dir)
        max_tokens: max output tokens (use 1024 to avoid truncation)
        temperature: sampling temperature
        api_key: override config API key
        base_url: override config base URL
        checkpoint_every: save checkpoint every N completions

    Returns:
        list of result records
    """
    output_path = Path(output_path)
    api_key = api_key or LLM_API_KEY
    base_url = base_url or LLM_BASE_URL

    # Load prompt template
    prompt_template = _load_prompt_template(prompt_file)

    # Set up LLM client (mirrors llm-api/src/main.py pattern)
    llm_kwargs: dict[str, Any] = {
        "model": model_id,
        "api_key": api_key,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if base_url:
        llm_kwargs["base_url"] = base_url

    llm = ChatOpenAI(**llm_kwargs)

    # Load checkpoint (skip already-done source_ids)
    done = _load_checkpoint(output_path)
    results: list[dict] = list(done.values())
    remaining = [r for r in source_records if r["source_id"] not in done]

    print(f"[INFO] {model_id}: {len(done)} done, {len(remaining)} remaining")

    for i, record in enumerate(tqdm(remaining, desc=f"Generating [{model_slug}]")):
        source_id = record["source_id"]
        source_text = record["source_text"]
        prompt = _fill_prompt(prompt_template, source_text)

        t0 = time.time()
        try:
            response = llm.invoke([HumanMessage(content=prompt)])
            simplified = response.content.strip()
            usage = response.response_metadata.get("token_usage", {})
            output_tokens = usage.get("completion_tokens", 0)
        except Exception as e:
            print(f"[ERROR] source_id={source_id}: {e}")
            simplified = ""
            output_tokens = 0

        elapsed_ms = int((time.time() - t0) * 1000)

        result = {
            "source_id": source_id,
            "source_text": source_text,
            "source_complexity": record.get("source_complexity"),
            "model_id": model_id,
            "model_slug": model_slug,
            "simplified_text": simplified,
            "output_tokens": output_tokens,
            "is_truncated": output_tokens >= max_tokens - 10,
            "processing_ms": elapsed_ms,
        }
        results.append(result)

        # Checkpoint
        if (i + 1) % checkpoint_every == 0:
            _save_checkpoint(output_path, results)

    _save_checkpoint(output_path, results)
    print(f"[INFO] Saved {len(results)} records to {output_path}")
    return results
