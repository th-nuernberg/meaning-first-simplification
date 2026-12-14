"""
Dimension 2: Bedeutungserhalt (Meaning Preservation / Omission Detection)

Metrics:
- BERTScore Recall (original as reference → low recall = content omission)
- Cosine similarity via multilingual sentence embeddings

Note: This dimension captures OMISSION (content dropped from original).
Faithfulness (content ADDED to output) is handled separately in faithfulness.py.

Paper reference: Diagnose (steps 4-5), section "The meaning-first protocol
(judge v2)".
"""

from __future__ import annotations

# Lazy-loaded models
_sentence_model = None
_bertscore_initialized = False


def _get_sentence_model():
    global _sentence_model
    if _sentence_model is None:
        from sentence_transformers import SentenceTransformer
        from src.config import SENTENCE_TRANSFORMER_ID

        _sentence_model = SentenceTransformer(SENTENCE_TRANSFORMER_ID)
    return _sentence_model


def score_semantic_similarity(source: str, simplified: str) -> dict[str, float]:
    """
    Compute cosine similarity between source and simplified text
    using multilingual sentence embeddings.

    A score close to 1.0 means the simplified text is semantically
    very close to the original (good meaning preservation).
    """
    if not source.strip() or not simplified.strip():
        return {"semantic_similarity": 0.0}

    model = _get_sentence_model()
    embeddings = model.encode([source, simplified], convert_to_tensor=True)

    from torch.nn.functional import cosine_similarity
    sim = cosine_similarity(embeddings[0].unsqueeze(0), embeddings[1].unsqueeze(0))
    return {"semantic_similarity": float(sim.item())}


def score_bertscore_batch(
    sources: list[str],
    simplifieds: list[str],
) -> dict[str, list[float]]:
    """
    Compute BERTScore for a batch of (source, simplified) pairs.

    Uses source as 'reference' and simplified as 'hypothesis'.
    - Precision: how much of the simplified is covered by the source vocabulary
    - Recall: how much of the source is covered by the simplified (omission indicator)
    - F1: harmonic mean

    Low recall → content from source was dropped (omission).

    Returns dict with lists of per-sample scores.
    """
    from bert_score import score as bert_score_fn
    from src.config import BERTSCORE_MODEL_TYPE

    if not sources or not simplifieds:
        return {"bertscore_precision": [], "bertscore_recall": [], "bertscore_f1": []}

    P, R, F1 = bert_score_fn(
        cands=simplifieds,
        refs=sources,
        model_type=BERTSCORE_MODEL_TYPE,
        lang="de",
        verbose=False,
        rescale_with_baseline=False,
    )

    return {
        "bertscore_precision": P.tolist(),
        "bertscore_recall": R.tolist(),
        "bertscore_f1": F1.tolist(),
    }


def score_meaning_single(source: str, simplified: str) -> dict[str, float]:
    """
    Compute all meaning preservation metrics for a single pair.
    For batch processing, prefer score_bertscore_batch + score_semantic_similarity.
    """
    sim = score_semantic_similarity(source, simplified)

    # BERTScore single item
    bs = score_bertscore_batch([source], [simplified])

    return {
        "semantic_similarity": sim["semantic_similarity"],
        "bertscore_precision": bs["bertscore_precision"][0] if bs["bertscore_precision"] else 0.0,
        "bertscore_recall": bs["bertscore_recall"][0] if bs["bertscore_recall"] else 0.0,
        "bertscore_f1": bs["bertscore_f1"][0] if bs["bertscore_f1"] else 0.0,
    }
