"""
Dimension 1: Simplizität

Metrics:
- Wiener Sachtextformel (Variante 1) — standard German readability formula
- Average sentence length (words)
- Average word length (characters)
- Complexity reduction via MiriUll/distilbert-german-text-complexity
"""

from __future__ import annotations

import re
import statistics
from typing import Any

import textstat

# Lazy-loaded complexity model
_complexity_pipeline = None


def _get_complexity_pipeline():
    global _complexity_pipeline
    if _complexity_pipeline is None:
        from transformers import pipeline
        from src.config import COMPLEXITY_MODEL_ID

        _complexity_pipeline = pipeline(
            "text-classification",
            model=COMPLEXITY_MODEL_ID,
            top_k=None,  # return all labels (regression model returns LABEL_0)
        )
    return _complexity_pipeline


def _predict_complexity(text: str) -> float:
    """
    Use distilbert-german-text-complexity to predict text complexity score.
    The model outputs a regression score via LABEL_0.
    Returns the raw score (higher = more complex).
    """
    pipe = _get_complexity_pipeline()
    result = pipe(text[:512], truncation=True)
    # result is list of [{"label": "LABEL_0", "score": float}]
    if isinstance(result[0], list):
        return result[0][0]["score"]
    return result[0]["score"]


def _tokenize_sentences_german(text: str) -> list[str]:
    """Simple German sentence tokenizer."""
    # Replace common abbreviations to prevent false splits
    abbrevs = ["z.B.", "bzw.", "Dr.", "Prof.", "Nr.", "Str.", "usw.", "etc.", "ggf.", "u.a.", "v.a."]
    placeholder = text
    for abbr in abbrevs:
        placeholder = placeholder.replace(abbr, abbr.replace(".", "<<<DOT>>>"))

    sentences = re.split(r"(?<=[.!?])\s+", placeholder.strip())
    sentences = [s.replace("<<<DOT>>>", ".").strip() for s in sentences if s.strip()]
    return sentences


def _tokenize_words(text: str) -> list[str]:
    return [w for w in re.split(r"\s+", text.strip()) if w]


def score_simplicity(text: str) -> dict[str, float]:
    """
    Compute simplicity metrics for a single text.

    Returns:
        wiener_sachtextformel: Schuljahrniveau (lower = simpler; typical range 4–15)
        avg_sentence_length_words: mean words per sentence
        avg_word_length_chars: mean characters per word (excl. punctuation)
        flesch_reading_ease: Flesch score adapted for German (higher = easier)
    """
    textstat.set_lang("de")

    sentences = _tokenize_sentences_german(text)
    words = _tokenize_words(text)
    word_chars = [re.sub(r"[^\w]", "", w) for w in words]
    word_chars = [w for w in word_chars if w]

    ws = textstat.wiener_sachtextformel(text, 1) if text.strip() else 0.0
    flesch = textstat.flesch_reading_ease(text) if text.strip() else 0.0

    avg_sent_len = len(words) / max(len(sentences), 1)
    avg_word_len = statistics.mean(len(w) for w in word_chars) if word_chars else 0.0

    return {
        "wiener_sachtextformel": ws,
        "avg_sentence_length_words": avg_sent_len,
        "avg_word_length_chars": avg_word_len,
        "flesch_reading_ease": flesch,
    }


def score_complexity_reduction(
    source: str,
    simplified: str,
    use_model: bool = True,
) -> dict[str, float]:
    """
    Compute complexity reduction from source to simplified text.

    Args:
        source: original complex text
        simplified: simplified version
        use_model: if True, also use distilbert-german-text-complexity model

    Returns:
        ws_source, ws_simplified, ws_reduction (positive = simpler)
        model_source, model_simplified, model_reduction (if use_model)
    """
    textstat.set_lang("de")

    ws_source = textstat.wiener_sachtextformel(source, 1)
    ws_simplified = textstat.wiener_sachtextformel(simplified, 1)
    ws_reduction = ws_source - ws_simplified  # positive = simplified is easier

    result: dict[str, float] = {
        "ws_source": ws_source,
        "ws_simplified": ws_simplified,
        "ws_reduction": ws_reduction,
    }

    if use_model and source.strip() and simplified.strip():
        try:
            model_source = _predict_complexity(source)
            model_simplified = _predict_complexity(simplified)
            result["model_complexity_source"] = model_source
            result["model_complexity_simplified"] = model_simplified
            result["model_complexity_reduction"] = model_source - model_simplified
        except Exception as e:
            print(f"[WARN] Complexity model failed: {e}")

    return result
