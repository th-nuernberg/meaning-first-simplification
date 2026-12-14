"""
Dimension 4: Faithfulness / Hallucination (EXTENSION beyond DEtect)

Detects extrinsic additions: content in the simplified output that
was NOT present in the original source text.

Primary:  NLI-based sentence-level entailment scoring
Secondary: LLM-as-Judge (structured JSON, spot-check only)

Note: This is distinct from Dimension 2 (Meaning/Omission).
- Omission  = source content missing in simplified  → low BERTScore recall
- Hallucination = new content in simplified not from source → low NLI entailment
"""

from __future__ import annotations

import json
import re

import nltk

# Ensure German punkt tokenizer is available
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

# Lazy-loaded NLI model
_nli_model = None
_nli_tokenizer = None
_nli_id2label: dict[int, str] | None = None

# Ein gemeinsames Lock fuer ALLE Nutzer des geteilten NLI-Modells/-Tokenizers
# (Gate, Coverage-Kritiker, Scripts): der HF-Fast-Tokenizer ist nicht
# threadsafe ("RuntimeError: Already borrowed" bei parallelen Aufrufen).
import threading
NLI_LOCK = threading.Lock()

# German abbreviations to protect during sentence splitting
_ABBREVIATIONS = [
    "z.B.", "bzw.", "Dr.", "Prof.", "Nr.", "Str.", "usw.", "etc.",
    "ggf.", "u.a.", "v.a.", "sog.", "ca.", "evtl.", "inkl.", "exkl.",
    "max.", "min.", "vgl.", "d.h.", "i.d.R.", "o.g.", "u.g.",
]


def _get_nli_model():
    global _nli_model, _nli_tokenizer, _nli_id2label
    # Lock auch um die Lazy-Initialisierung: paralleler transformers-Erstimport
    # aus mehreren Threads wirft ImportError (partiell initialisiertes Modul).
    with NLI_LOCK:
        return _get_nli_model_locked()


def _get_nli_model_locked():
    global _nli_model, _nli_tokenizer, _nli_id2label
    if _nli_model is None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from src.config import NLI_MODEL_ID

        print(f"[INFO] Loading NLI model: {NLI_MODEL_ID}")
        _nli_tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_ID)
        _nli_model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_ID)
        _nli_model.eval()

        # Verify label mapping (critical: order varies between models)
        _nli_id2label = _nli_model.config.id2label
        print(f"[INFO] NLI label mapping: {_nli_id2label}")

        # Sanity check: "Der Himmel ist blau." ENTAILS "Es ist ein Himmel vorhanden."
        # but does NOT entail "Es regnet." (contradiction/neutral)
    return _nli_model, _nli_tokenizer, _nli_id2label


def _tokenize_sentences(text: str) -> list[str]:
    """
    Split German text into sentences, protecting abbreviations.
    """
    protected = text
    for abbr in _ABBREVIATIONS:
        protected = protected.replace(abbr, abbr.replace(".", "<<<DOT>>>"))

    try:
        sents = nltk.sent_tokenize(protected, language="german")
    except Exception:
        sents = re.split(r"(?<=[.!?])\s+", protected.strip())

    sents = [s.replace("<<<DOT>>>", ".").strip() for s in sents if s.strip()]
    return sents


def _get_entailment_label(id2label: dict) -> str:
    """Find the correct label string for 'entailment' in this model's mapping."""
    for label in id2label.values():
        if "entail" in label.lower():
            return label
    # Fallback: mDeBERTa-v3-base-mnli-xnli uses "entailment"
    return "entailment"


def score_nli_faithfulness(
    source: str,
    simplified: str,
    batch_size: int = 16,
    threshold: float = 0.5,
) -> dict:
    """
    Compute NLI-based faithfulness score.

    For each sentence in 'simplified', check whether it is entailed by 'source'.
    Sentences NOT entailed by the source are flagged as potential hallucinations.

    Args:
        source: original complex text (premise)
        simplified: simplified output (decomposed into hypothesis sentences)
        batch_size: NLI inference batch size
        threshold: minimum entailment probability to count as entailed

    Returns:
        faithfulness_score: fraction of sentences with entailment (0-1, higher=better)
        hallucinated_count: number of non-entailed sentences
        total_sentences: total sentences in simplified
        sentence_scores: list of per-sentence entailment probabilities
        flagged_sentences: list of sentences with entailment prob < threshold
    """
    import torch

    if not source.strip() or not simplified.strip():
        return {
            "faithfulness_score": 1.0,
            "hallucinated_count": 0,
            "total_sentences": 0,
            "sentence_scores": [],
            "flagged_sentences": [],
        }

    model, tokenizer, id2label = _get_nli_model()
    entailment_label = _get_entailment_label(id2label)
    entailment_idx = next(k for k, v in id2label.items() if v == entailment_label)

    sentences = _tokenize_sentences(simplified)
    if not sentences:
        return {
            "faithfulness_score": 1.0,
            "hallucinated_count": 0,
            "total_sentences": 0,
            "sentence_scores": [],
            "flagged_sentences": [],
        }

    entailment_probs: list[float] = []

    # Process in batches
    for i in range(0, len(sentences), batch_size):
        batch_sents = sentences[i : i + batch_size]
        # Each hypothesis paired with the full source as premise
        premises = [source] * len(batch_sents)
        hypotheses = batch_sents

        with NLI_LOCK:
            inputs = tokenizer(
                premises,
                hypotheses,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            )

            with torch.no_grad():
                logits = model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)
                batch_entail_probs = probs[:, entailment_idx].tolist()

        entailment_probs.extend(batch_entail_probs)

    entailed = [p >= threshold for p in entailment_probs]
    faithfulness_score = sum(entailed) / len(entailed) if entailed else 1.0
    flagged = [
        {"sentence": s, "entailment_prob": p}
        for s, p, e in zip(sentences, entailment_probs, entailed)
        if not e
    ]

    return {
        "faithfulness_score": faithfulness_score,
        "hallucinated_count": len(flagged),
        "total_sentences": len(sentences),
        "sentence_scores": entailment_probs,
        "flagged_sentences": flagged,
    }


def score_faithfulness_llm_judge(
    source: str,
    simplified: str,
    llm_client,
) -> dict:
    """
    LLM-as-Judge for faithfulness (spot-check, 20 texts per model).

    Returns:
        hallucination_detected: bool
        hallucination_examples: list of hallucinated sentences
        faithfulness_rating: 1-5 (5 = fully faithful)
    """
    from langchain_core.messages import HumanMessage
    from src.config import FAITHFULNESS_JUDGE_PROMPT

    prompt = FAITHFULNESS_JUDGE_PROMPT.format(source=source, simplified=simplified)

    try:
        response = llm_client.invoke([HumanMessage(content=prompt)])
        content = response.content.strip()
        json_match = re.search(r"\{.*\}", content, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())
            return {
                "hallucination_detected": bool(data.get("hallucination_detected", False)),
                "hallucination_examples": data.get("hallucination_examples", []),
                "faithfulness_rating": float(data.get("faithfulness_rating", 3)),
            }
    except Exception as e:
        print(f"[WARN] Faithfulness judge failed: {e}")

    return {
        "hallucination_detected": None,
        "hallucination_examples": [],
        "faithfulness_rating": None,
    }
