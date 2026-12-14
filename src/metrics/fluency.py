"""
Dimension 3: Flüssigkeit (Fluency)

Primary: Perplexity via German GPT-2 (dbmdz/german-gpt2)
Fallback: LLM-as-Judge (1-5 rating) when perplexity is unavailable or unstable.

Note: Einfache Sprache texts are intentionally short and simple, which
can cause perplexity to behave counter-intuitively (very short sentences
may have lower perplexity even when unnatural). Use LLM-judge as sanity check.
"""

from __future__ import annotations

import json
import math
import re

# Lazy-loaded models
_fluency_model = None
_fluency_tokenizer = None
_fluency_model_available = None


def _check_fluency_model() -> bool:
    """Returns True if the German GPT-2 model can be loaded."""
    global _fluency_model_available
    if _fluency_model_available is not None:
        return _fluency_model_available
    try:
        from transformers import GPT2LMHeadModel, GPT2Tokenizer
        from src.config import FLUENCY_MODEL_ID
        _fluency_model_available = True
    except Exception:
        _fluency_model_available = False
    return _fluency_model_available


def _get_fluency_model():
    global _fluency_model, _fluency_tokenizer
    if _fluency_model is None:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from src.config import FLUENCY_MODEL_ID
        import torch

        _fluency_tokenizer = AutoTokenizer.from_pretrained(FLUENCY_MODEL_ID)
        _fluency_model = AutoModelForCausalLM.from_pretrained(FLUENCY_MODEL_ID)
        _fluency_model.eval()
    return _fluency_model, _fluency_tokenizer


def score_perplexity(text: str) -> float | None:
    """
    Compute perplexity of text using German GPT-2.
    Lower perplexity = more fluent/natural German.
    Returns None if model unavailable or text is empty.
    """
    if not text.strip():
        return None

    try:
        import torch
        model, tokenizer = _get_fluency_model()

        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss.item()

        return math.exp(loss)
    except Exception as e:
        print(f"[WARN] Perplexity computation failed: {e}")
        return None


def score_fluency_llm_judge(
    simplified: str,
    llm_client,
    model_id: str,
) -> dict[str, float | list[str]]:
    """
    Use LLM as judge for fluency (1-5 scale).

    Args:
        simplified: simplified text to evaluate
        llm_client: initialized LangChain ChatOpenAI instance
        model_id: model to use for judging

    Returns:
        fluency_rating (1-5), fluency_issues (list of strings)
    """
    from langchain_core.messages import HumanMessage
    from src.config import FLUENCY_JUDGE_PROMPT

    prompt = FLUENCY_JUDGE_PROMPT.format(simplified=simplified)

    try:
        response = llm_client.invoke([HumanMessage(content=prompt)])
        content = response.content.strip()
        # Extract JSON from response
        json_match = re.search(r"\{.*\}", content, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())
            return {
                "fluency_rating": float(data.get("fluency_rating", 3)),
                "fluency_issues": data.get("fluency_issues", []),
            }
    except Exception as e:
        print(f"[WARN] Fluency judge failed: {e}")

    return {"fluency_rating": 3.0, "fluency_issues": ["evaluation failed"]}


def score_fluency(
    text: str,
    llm_client=None,
    judge_model_id: str | None = None,
    use_perplexity: bool = True,
) -> dict[str, float | None]:
    """
    Compute fluency metrics for a single text.

    Returns:
        perplexity: raw perplexity score (None if unavailable)
        perplexity_normalized: normalized to 0-1 (1 = best fluency), None if unavailable
        fluency_rating: LLM judge rating 1-5 (None if not requested)
    """
    result: dict = {}

    if use_perplexity:
        ppl = score_perplexity(text)
        result["perplexity"] = ppl
        # Normalize perplexity: typical range 10-500 for German text
        # Use sigmoid-like normalization: score = 1 / (1 + log(ppl/10))
        if ppl is not None and ppl > 0:
            import math
            # Map ppl=10 → ~1.0, ppl=100 → ~0.5, ppl=1000 → ~0.2
            result["perplexity_normalized"] = 1.0 / (1.0 + math.log(max(ppl, 1) / 10))
        else:
            result["perplexity_normalized"] = None

    if llm_client is not None and judge_model_id is not None:
        judge_result = score_fluency_llm_judge(text, llm_client, judge_model_id)
        result["fluency_rating"] = judge_result["fluency_rating"]
        result["fluency_issues"] = judge_result["fluency_issues"]

    return result
