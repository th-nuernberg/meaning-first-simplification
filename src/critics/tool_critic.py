"""Ebene 1: Deterministischer Tool-Kritiker (WS, DistilBERT-Complexity, Satzstatistik).

Human-validierte Signale (Scenario 177): WS-Reduktion ρ=+0.654,
Complexity-Reduktion ρ=+0.644. Schwellen aus data/critic_thresholds.json
(kalibriert auf den "Gut"-Bucket der menschlichen Annotationen).

Paper reference: Validate (step 3), section "Automatic metrics";
Supplementary "Critic thresholds".
"""
from __future__ import annotations

import json
from pathlib import Path

from src.metrics.simplicity import score_simplicity, _predict_complexity

_THRESHOLD_FILE = Path(__file__).parent.parent.parent / "data" / "critic_thresholds.json"

DEFAULT_THRESHOLDS = {
    "max_complexity": 3.5,          # DistilBERT-MOS (1-7); Gut-Bucket-kalibriert
    "max_wiener_sachtextformel": 8.0,
    "max_avg_sentence_length": 11.0,
}


def load_thresholds() -> dict:
    if _THRESHOLD_FILE.exists():
        return json.load(open(_THRESHOLD_FILE))
    return dict(DEFAULT_THRESHOLDS)


def critique(text: str, thresholds: dict | None = None) -> dict:
    """Bewertet einen vereinfachten Text. Gibt Verdict mit actionable Feedback."""
    t = thresholds or load_thresholds()
    simp = score_simplicity(text)
    complexity = _predict_complexity(text)

    violations = []
    if complexity > t["max_complexity"]:
        violations.append(
            f"Text ist noch zu komplex (Komplexitäts-Score {complexity:.1f}, "
            f"Ziel ≤ {t['max_complexity']:.1f}). Verwende einfachere Wörter und kürzere Sätze."
        )
    if simp["wiener_sachtextformel"] > t["max_wiener_sachtextformel"]:
        violations.append(
            f"Lesbarkeitsniveau zu hoch (Wiener Sachtextformel {simp['wiener_sachtextformel']:.1f}, "
            f"Ziel ≤ {t['max_wiener_sachtextformel']:.1f})."
        )
    if simp["avg_sentence_length_words"] > t["max_avg_sentence_length"]:
        violations.append(
            f"Sätze sind zu lang (Ø {simp['avg_sentence_length_words']:.1f} Wörter, "
            f"Ziel ≤ {t['max_avg_sentence_length']:.0f}). Teile lange Sätze auf."
        )

    return {
        "passed": not violations,
        "violations": violations,
        "metrics": {
            "complexity": complexity,
            "wiener_sachtextformel": simp["wiener_sachtextformel"],
            "avg_sentence_length_words": simp["avg_sentence_length_words"],
        },
    }
