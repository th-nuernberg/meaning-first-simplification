"""
Script 02: Generate simplifications with additional LLM models.

Reads benchmark_dataset.json, calls configured models on the same
100 source texts, saves results to outputs/generations/<slug>.json.

Supports crash-safe resume: re-running skips already-completed source_ids.

Usage:
    poetry run python scripts/02_generate_new.py
    poetry run python scripts/02_generate_new.py --model meta-llama/Llama-3.3-70B-Instruct
    poetry run python scripts/02_generate_new.py --prompt intermediate  # use level-2 prompt
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import json

from src.config import (
    DATA_DIR,
    GENERATIONS_DIR,
    GENERATION_MODELS,
    LLM_API_KEY,
    LLM_BASE_URL,
)
from src.generator import run_generation


def load_benchmark(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Generate new LLM simplifications")
    parser.add_argument("--model", default=None, help="Model ID to run (default: all configured)")
    parser.add_argument(
        "--prompt",
        default="simple",
        choices=["simple", "intermediate"],
        help="Prompt level to use",
    )
    args = parser.parse_args()

    benchmark_path = DATA_DIR / "benchmark_dataset.json"
    if not benchmark_path.exists():
        print("[ERROR] benchmark_dataset.json not found. Run 01_prepare_dataset.py first.")
        sys.exit(1)

    records = load_benchmark(benchmark_path)
    source_records = [
        {"source_id": r["source_id"], "source_text": r["source_text"], "source_complexity": r["source_complexity"]}
        for r in records
    ]

    prompt_file = f"simplification_{args.prompt}.md"

    print("=" * 60)
    print(f"Step 02: Generate with new models (prompt: {args.prompt})")
    print(f"Source texts: {len(source_records)}")
    print("=" * 60)

    if not LLM_API_KEY:
        print("[ERROR] No LLM_API_KEY found. Set it in .env file.")
        sys.exit(1)

    # Determine which models to run
    models_to_run = GENERATION_MODELS
    if args.model:
        if args.model not in GENERATION_MODELS:
            print(f"[ERROR] Model '{args.model}' not in GENERATION_MODELS. Available:")
            for m in GENERATION_MODELS:
                print(f"  - {m}")
            sys.exit(1)
        models_to_run = {args.model: GENERATION_MODELS[args.model]}

    GENERATIONS_DIR.mkdir(parents=True, exist_ok=True)

    for model_id, model_cfg in models_to_run.items():
        slug = model_cfg["slug"]
        if args.prompt == "intermediate":
            slug = f"{slug}_intermediate"

        output_path = GENERATIONS_DIR / f"{slug}.json"
        print(f"\n{'─' * 40}")
        print(f"Model: {model_id}")
        print(f"Output: {output_path}")

        run_generation(
            source_records=source_records,
            model_id=model_id,
            model_slug=slug,
            output_path=output_path,
            prompt_file=prompt_file,
            max_tokens=model_cfg.get("max_tokens", 1024),
            temperature=model_cfg.get("temperature", 0.7),
            api_key=LLM_API_KEY,
            base_url=LLM_BASE_URL,
        )

    print("\n[DONE] Generation complete.")


if __name__ == "__main__":
    main()
