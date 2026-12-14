"""
Composite Quality Score

Combines all four dimensions into a single comparable score per model.
Weights are configurable in config.py.

Score normalization conventions:
- faithfulness_score:      already 0-1 (higher = better) → use as-is
- simplicity (WS):         lower = simpler, typical 4-15 → invert & normalize
- meaning (BERTScore F1):  already 0-1 (higher = better) → use as-is
- fluency:                 perplexity_normalized 0-1 OR fluency_rating/5
"""

from __future__ import annotations

import math

from src.config import WEIGHTS


def normalize_wiener(ws_score: float, ws_min: float = 4.0, ws_max: float = 15.0) -> float:
    """
    Normalize Wiener Sachtextformel to 0-1 scale where 1 = simplest.

    WS is a school grade level (Schuljahr):
    - Lower value = simpler (Einfache Sprache targets ~6-8)
    - Higher value = more complex (academic texts ~12-15)
    """
    # Clamp to expected range
    ws = max(ws_min, min(ws_max, ws_score))
    # Invert: lower WS → higher normalized score
    return 1.0 - (ws - ws_min) / (ws_max - ws_min)


def normalize_fluency(
    perplexity_normalized: float | None,
    fluency_rating: float | None,
) -> float:
    """
    Return a 0-1 fluency score, preferring perplexity_normalized,
    falling back to fluency_rating/5.
    """
    if perplexity_normalized is not None:
        return float(perplexity_normalized)
    if fluency_rating is not None:
        return float(fluency_rating) / 5.0
    return 0.5  # neutral fallback


def compute_composite_score(
    faithfulness_score: float | None,
    ws_simplified: float | None,
    bertscore_f1: float | None,
    perplexity_normalized: float | None = None,
    fluency_rating: float | None = None,
    weights: dict[str, float] | None = None,
) -> dict[str, float]:
    """
    Compute the composite quality score and all normalized sub-scores.

    Args:
        faithfulness_score: NLI-based faithfulness (0-1)
        ws_simplified: Wiener Sachtextformel of simplified text
        bertscore_f1: BERTScore F1 (0-1)
        perplexity_normalized: normalized perplexity (0-1, higher=better)
        fluency_rating: LLM judge rating (1-5)
        weights: dict with keys 'faithfulness', 'simplicity', 'meaning', 'fluency'

    Returns:
        Dict with normalized scores and weighted composite.
    """
    w = weights or WEIGHTS

    # Normalize each dimension to 0-1
    faith_norm = float(faithfulness_score) if faithfulness_score is not None else 0.5
    simp_norm = normalize_wiener(ws_simplified) if ws_simplified is not None else 0.5
    mean_norm = float(bertscore_f1) if bertscore_f1 is not None else 0.5
    flu_norm = normalize_fluency(perplexity_normalized, fluency_rating)

    composite = (
        w.get("faithfulness", 0.25) * faith_norm
        + w.get("simplicity", 0.30) * simp_norm
        + w.get("meaning", 0.25) * mean_norm
        + w.get("fluency", 0.20) * flu_norm
    )

    return {
        "faithfulness_norm": faith_norm,
        "simplicity_norm": simp_norm,
        "meaning_norm": mean_norm,
        "fluency_norm": flu_norm,
        "composite_score": composite,
    }


def aggregate_model_scores(records: list[dict]) -> dict[str, float]:
    """
    Aggregate per-text scores for a model into a summary (mean ± std).

    Args:
        records: list of score dicts (one per text)

    Returns:
        Dict with mean and std for each numeric metric.
    """
    import statistics

    if not records:
        return {}

    # Collect all numeric keys
    numeric_keys = [k for k, v in records[0].items() if isinstance(v, (int, float)) and v is not None]

    result = {}
    for key in numeric_keys:
        values = [r[key] for r in records if r.get(key) is not None]
        if values:
            result[f"{key}_mean"] = statistics.mean(values)
            result[f"{key}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0

    return result
