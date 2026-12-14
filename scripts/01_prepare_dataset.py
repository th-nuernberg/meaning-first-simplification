"""
Script 01: Prepare the benchmark dataset.

Reads all existing generation files, extracts a consistent 100-text subset
stratified by complexity quartile, and saves benchmark_dataset.json.

Usage:
    poetry run python scripts/01_prepare_dataset.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import pandas as pd

from src.config import DATA_DIR, BENCHMARK_N
from src.data_loader import (
    load_all_existing_generations,
    build_benchmark_dataset,
    get_model_columns,
)


def main():
    output_path = DATA_DIR / "benchmark_dataset.json"

    print("=" * 60)
    print("Step 01: Prepare benchmark dataset")
    print("=" * 60)

    # Load all existing generation files
    generations = load_all_existing_generations()
    if not generations:
        print("[ERROR] No generation files found. Check GENERATION_FILES in config.py")
        sys.exit(1)

    # Build benchmark subset
    df = build_benchmark_dataset(generations, n_samples=BENCHMARK_N)

    # Save to JSON
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    records = df.to_dict(orient="records")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"\n[OK] Saved {len(records)} records → {output_path}")

    # Print summary statistics
    print("\n--- Dataset Summary ---")
    print(f"Total texts: {len(df)}")
    print(f"Complexity range: {df['source_complexity'].min():.2f} – {df['source_complexity'].max():.2f}")
    print(f"Mean complexity: {df['source_complexity'].mean():.2f}")

    model_cols = get_model_columns(df)
    print(f"\nModels in dataset: {len(model_cols)}")
    for col in model_cols:
        non_empty = df[col].apply(lambda x: bool(str(x).strip())).sum()
        avg_len = df[col].apply(lambda x: len(str(x).split())).mean()
        print(f"  {col}: {non_empty}/{len(df)} outputs, avg {avg_len:.0f} words")

    avg_source_len = df["source_text"].apply(lambda x: len(str(x).split())).mean()
    print(f"\nAvg source length: {avg_source_len:.0f} words")


if __name__ == "__main__":
    main()
