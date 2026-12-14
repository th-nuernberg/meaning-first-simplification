"""
Script 03: Run all 4 evaluation dimensions on all model outputs.

Reads benchmark_dataset.json + any generation files in outputs/generations/,
runs all metrics, and saves per-text scores to outputs/scores/all_scores.json.

Dimensions evaluated:
  1. Simplizität     — Wiener Sachtextformel + complexity reduction
  2. Bedeutungserhalt — BERTScore recall + semantic similarity
  3. Flüssigkeit     — perplexity (+ LLM judge fallback)
  4. Faithfulness    — NLI-based (+ LLM judge spot-check)

Usage:
    poetry run python scripts/03_evaluate.py
    poetry run python scripts/03_evaluate.py --skip-nli      # fast run without NLI
    poetry run python scripts/03_evaluate.py --llm-judge     # include LLM judge
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import json
import random

import pandas as pd
from tqdm import tqdm

from src.config import (
    DATA_DIR,
    GENERATIONS_DIR,
    SCORES_DIR,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_JUDGE_N,
    RANDOM_SEED,
    NLI_BATCH_SIZE,
)
from src.data_loader import load_benchmark_from_file, get_model_columns, add_model_to_benchmark
from src.metrics.simplicity import score_simplicity, score_complexity_reduction
from src.metrics.meaning import score_bertscore_batch, score_semantic_similarity
from src.metrics.fluency import score_fluency
from src.metrics.faithfulness import score_nli_faithfulness, score_faithfulness_llm_judge
from src.metrics.composite import compute_composite_score, aggregate_model_scores


def load_additional_generations(df: pd.DataFrame) -> pd.DataFrame:
    """Load any new generation files from outputs/generations/ and add to benchmark."""
    if not GENERATIONS_DIR.exists():
        return df

    for gen_file in GENERATIONS_DIR.glob("*.json"):
        slug = gen_file.stem
        col = f"{slug}_simplified"
        if col in df.columns:
            print(f"[INFO] Already have {col}, skipping")
            continue

        with open(gen_file, encoding="utf-8") as f:
            records = json.load(f)

        df = add_model_to_benchmark(df, slug, records)
        print(f"[INFO] Added {col} from {gen_file.name}")

    return df


def get_llm_judge_client():
    """Initialize LLM client for judging (same pattern as llm-api)."""
    from langchain_openai import ChatOpenAI

    kwargs = {"model": "meta-llama/Llama-3.3-70B-Instruct", "api_key": LLM_API_KEY}
    if LLM_BASE_URL:
        kwargs["base_url"] = LLM_BASE_URL
    return ChatOpenAI(**kwargs)


def evaluate_model(
    df: pd.DataFrame,
    model_col: str,
    run_nli: bool = True,
    run_llm_judge: bool = False,
    judge_client=None,
) -> list[dict]:
    """
    Evaluate all 4 dimensions for one model's outputs.
    Returns list of per-text score dicts.
    """
    model_label = model_col.replace("_simplified", "")
    print(f"\n{'═' * 50}")
    print(f"Evaluating: {model_label}")
    print(f"{'═' * 50}")

    sources = df["source_text"].tolist()
    simplifieds = df[model_col].tolist()
    source_ids = df["source_id"].tolist()

    # --- Dimension 2: BERTScore (batch, efficient) ---
    print("[2/4] Computing BERTScore (meaning preservation)...")
    bs_scores = score_bertscore_batch(sources, simplifieds)

    # --- Select spot-check indices for LLM judge ---
    rng = random.Random(RANDOM_SEED)
    judge_indices = rng.sample(range(len(df)), min(LLM_JUDGE_N, len(df)))

    results = []
    for i, (sid, source, simplified) in enumerate(
        tqdm(zip(source_ids, sources, simplifieds), total=len(df), desc=model_label)
    ):
        record: dict = {"source_id": sid, "model": model_label}

        # --- Dimension 1: Simplizität ---
        simp = score_simplicity(simplified)
        compl_red = score_complexity_reduction(source, simplified, use_model=True)
        record.update(simp)
        record.update(compl_red)

        # --- Dimension 2: Bedeutungserhalt ---
        sim = score_semantic_similarity(source, simplified)
        record.update(sim)
        record["bertscore_precision"] = bs_scores["bertscore_precision"][i]
        record["bertscore_recall"] = bs_scores["bertscore_recall"][i]
        record["bertscore_f1"] = bs_scores["bertscore_f1"][i]

        # --- Dimension 3: Flüssigkeit ---
        flu = score_fluency(
            simplified,
            llm_client=judge_client if (run_llm_judge and i in judge_indices) else None,
            judge_model_id="meta-llama/Llama-3.3-70B-Instruct",
            use_perplexity=True,
        )
        record["perplexity"] = flu.get("perplexity")
        record["perplexity_normalized"] = flu.get("perplexity_normalized")
        record["fluency_rating"] = flu.get("fluency_rating")

        # --- Dimension 4: Faithfulness / Hallucination ---
        if run_nli:
            faith = score_nli_faithfulness(source, simplified, batch_size=NLI_BATCH_SIZE)
            record["faithfulness_score"] = faith["faithfulness_score"]
            record["hallucinated_count"] = faith["hallucinated_count"]
            record["total_sentences"] = faith["total_sentences"]
            record["flagged_sentences"] = faith["flagged_sentences"]
        else:
            record["faithfulness_score"] = None

        # LLM judge faithfulness (spot-check only)
        if run_llm_judge and i in judge_indices and judge_client is not None:
            faith_judge = score_faithfulness_llm_judge(source, simplified, judge_client)
            record["judge_hallucination_detected"] = faith_judge["hallucination_detected"]
            record["judge_hallucination_examples"] = faith_judge["hallucination_examples"]
            record["judge_faithfulness_rating"] = faith_judge["faithfulness_rating"]

        # --- Composite Score ---
        composite = compute_composite_score(
            faithfulness_score=record.get("faithfulness_score"),
            ws_simplified=record.get("wiener_sachtextformel"),
            bertscore_f1=record.get("bertscore_f1"),
            perplexity_normalized=record.get("perplexity_normalized"),
            fluency_rating=record.get("fluency_rating"),
        )
        record.update(composite)

        results.append(record)

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate all LLM outputs")
    parser.add_argument("--skip-nli", action="store_true", help="Skip NLI faithfulness (fast mode)")
    parser.add_argument("--llm-judge", action="store_true", help="Include LLM-as-judge spot checks")
    args = parser.parse_args()

    benchmark_path = DATA_DIR / "benchmark_dataset.json"
    if not benchmark_path.exists():
        print("[ERROR] Run 01_prepare_dataset.py first.")
        sys.exit(1)

    print("=" * 60)
    print("Step 03: Evaluate all models on all 4 dimensions")
    print("=" * 60)

    df = load_benchmark_from_file(benchmark_path)
    df = load_additional_generations(df)

    model_cols = get_model_columns(df)
    print(f"\nModels to evaluate: {len(model_cols)}")
    for col in model_cols:
        print(f"  - {col}")

    judge_client = get_llm_judge_client() if args.llm_judge else None

    # Pre-load NLI model once (avoid reloading for each model)
    if not args.skip_nli:
        print("\n[INFO] Pre-loading NLI model...")
        from src.metrics.faithfulness import _get_nli_model
        _get_nli_model()

    all_results: dict[str, list[dict]] = {}

    for col in model_cols:
        results = evaluate_model(
            df,
            model_col=col,
            run_nli=not args.skip_nli,
            run_llm_judge=args.llm_judge,
            judge_client=judge_client,
        )
        all_results[col] = results

    # Save results
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    output_path = SCORES_DIR / "all_scores.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)

    print(f"\n[OK] Saved scores → {output_path}")

    # Print quick summary
    print("\n--- Quick Summary (means) ---")
    print(f"{'Model':<35} {'Faithful':>9} {'WS':>8} {'BSc-F1':>8} {'Composite':>10}")
    print("─" * 75)
    for col, results in all_results.items():
        label = col.replace("_simplified", "")[:33]
        valid = [r for r in results if r.get("faithfulness_score") is not None]
        faith = sum(r["faithfulness_score"] for r in valid) / len(valid) if valid else float("nan")
        ws = sum(r["wiener_sachtextformel"] for r in results) / len(results)
        bsc = sum(r["bertscore_f1"] for r in results) / len(results)
        comp = sum(r["composite_score"] for r in results) / len(results)
        print(f"{label:<35} {faith:>9.3f} {ws:>8.2f} {bsc:>8.3f} {comp:>10.3f}")


if __name__ == "__main__":
    main()
