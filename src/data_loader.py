"""
Data loading and benchmark dataset preparation.

Parses generation_*.json files from the easylanguage-ai/ directory
and produces a clean, consistent benchmark subset.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import GENERATION_FILES, BENCHMARK_N, RANDOM_SEED


def load_generation_file(path: str | Path) -> list[dict[str, Any]]:
    """
    Parse a generation_*.json file.

    Top-level structure:
        {
          "job": {...},
          "metadata": {...},
          "outputs": [
            {
              "status": "completed" | ...,
              "prompt_variables": {"id": int, "content": str, "complexity": float, ...},
              "llm_model_name": str,
              "generated_content": str,
              "tokens": {"input": int, "output": int},
              "cost_usd": float,
              "processing_time_ms": int,
              ...
            },
            ...
          ]
        }

    Returns a list of normalized records.
    """
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    # Handle both top-level dict (with 'outputs' key) and bare list
    if isinstance(raw, dict):
        items = raw.get("outputs", [])
    else:
        items = raw

    records = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("status") != "completed":
            continue

        pv = item.get("prompt_variables", {})
        output_tokens = item.get("tokens", {}).get("output", 0)

        records.append(
            {
                "source_id": pv.get("id"),
                "source_text": pv.get("content", ""),
                "source_complexity": pv.get("complexity", None),
                "model_id": item.get("llm_model_name", "unknown"),
                "simplified_text": item.get("generated_content", ""),
                "output_tokens": output_tokens,
                "is_truncated": output_tokens >= 250,  # max_tokens was 256
                "cost_usd": item.get("cost_usd", 0.0),
                "processing_ms": item.get("processing_time_ms", 0),
            }
        )
    return records


def load_all_existing_generations() -> dict[str, list[dict]]:
    """Load all pre-existing generation files defined in config.GENERATION_FILES."""
    result = {}
    for model_label, path in GENERATION_FILES.items():
        if not Path(path).exists():
            print(f"[WARN] Generation file not found: {path}")
            continue
        records = load_generation_file(path)
        result[model_label] = records
        print(f"[INFO] Loaded {len(records)} records for {model_label}")
    return result


def build_benchmark_dataset(
    generations: dict[str, list[dict]],
    n_samples: int = BENCHMARK_N,
    exclude_truncated: bool = True,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Build a consistent benchmark subset across all models.

    Strategy:
    - Start from the first model's source texts as ground truth
    - Find source_ids present in ALL models (intersection)
    - Optionally exclude truncated outputs from any model
    - Stratify by complexity quartile for representative sampling
    - Return wide-format DataFrame: one row per source text

    Columns: source_id, source_text, source_complexity, <model_label>_simplified, ...
    """
    if not generations:
        raise ValueError("No generation data loaded.")

    model_labels = list(generations.keys())

    # Index each model's records by source_id
    indexed: dict[str, dict[int, dict]] = {}
    for label, records in generations.items():
        idx: dict[int, dict] = {}
        for r in records:
            sid = r["source_id"]
            if sid is None:
                continue
            # If duplicate source_id (shouldn't happen), keep first
            if sid not in idx:
                idx[sid] = r
        indexed[label] = idx

    # Intersection of source_ids across all models
    common_ids = set(indexed[model_labels[0]].keys())
    for label in model_labels[1:]:
        common_ids &= set(indexed[label].keys())
    print(f"[INFO] Common source IDs across all models: {len(common_ids)}")

    # Optionally exclude IDs where any model produced a truncated output
    if exclude_truncated:
        before = len(common_ids)
        common_ids = {
            sid
            for sid in common_ids
            if not any(indexed[label][sid]["is_truncated"] for label in model_labels)
        }
        print(f"[INFO] After excluding truncated: {len(common_ids)} (removed {before - len(common_ids)})")

    # Build base DataFrame from first model's data
    base_label = model_labels[0]
    rows = [
        {
            "source_id": sid,
            "source_text": indexed[base_label][sid]["source_text"],
            "source_complexity": indexed[base_label][sid]["source_complexity"],
        }
        for sid in common_ids
        if indexed[base_label][sid]["source_text"].strip()
    ]
    df = pd.DataFrame(rows).sort_values("source_id").reset_index(drop=True)

    # Stratified sampling by complexity quartile
    df["complexity_quartile"] = pd.qcut(
        df["source_complexity"].fillna(df["source_complexity"].median()),
        q=4,
        labels=False,
        duplicates="drop",
    )
    n_per_quartile = max(1, n_samples // df["complexity_quartile"].nunique())
    rng = random.Random(seed)

    sampled_ids: list[int] = []
    for q in sorted(df["complexity_quartile"].unique()):
        group_ids = df[df["complexity_quartile"] == q]["source_id"].tolist()
        rng.shuffle(group_ids)
        sampled_ids.extend(group_ids[:n_per_quartile])

    # Top up to exactly n_samples if needed
    remaining = [sid for sid in df["source_id"].tolist() if sid not in sampled_ids]
    rng.shuffle(remaining)
    sampled_ids.extend(remaining[: max(0, n_samples - len(sampled_ids))])
    sampled_ids = sampled_ids[:n_samples]

    df = df[df["source_id"].isin(sampled_ids)].copy()
    df = df.drop(columns=["complexity_quartile"])

    # Attach simplified texts from each model
    for label in model_labels:
        col = f"{_slug(label)}_simplified"
        df[col] = df["source_id"].map(
            lambda sid, lbl=label: indexed[lbl].get(sid, {}).get("simplified_text", "")
        )

    df = df.reset_index(drop=True)
    print(f"[INFO] Benchmark dataset: {len(df)} texts, {len(df.columns)} columns")
    return df


def load_benchmark_from_file(path: str | Path) -> pd.DataFrame:
    """Load a previously saved benchmark dataset JSON."""
    return pd.read_json(path, orient="records")


def add_model_to_benchmark(
    df: pd.DataFrame,
    model_label: str,
    generation_records: list[dict],
) -> pd.DataFrame:
    """Add a new model's outputs to an existing benchmark DataFrame."""
    idx = {r["source_id"]: r["simplified_text"] for r in generation_records}
    col = f"{_slug(model_label)}_simplified"
    df[col] = df["source_id"].map(lambda sid: idx.get(sid, ""))
    return df


def _slug(model_label: str) -> str:
    """Convert a model label to a safe column name slug."""
    return (
        model_label.lower()
        .replace("/", "_")
        .replace("-", "_")
        .replace(".", "_")
        .replace(" ", "_")
    )


def get_model_columns(df: pd.DataFrame) -> list[str]:
    """Return column names corresponding to model simplified outputs."""
    return [c for c in df.columns if c.endswith("_simplified")]


def get_model_label_from_col(col: str) -> str:
    """Reverse the slug: 'mistral_small_3_2_24b_simplified' → readable label."""
    return col.replace("_simplified", "").replace("_", " ").title()
