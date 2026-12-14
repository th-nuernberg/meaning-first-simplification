"""
Script 04: Generate evaluation report.

Reads outputs/scores/all_scores.json and produces:
  - outputs/report/results_table.csv   (full per-text scores)
  - outputs/report/results_summary.md  (aggregated table: mean ± std per model)
  - outputs/report/figures/            (bar charts + radar chart)

Usage:
    poetry run python scripts/04_report.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import statistics

import matplotlib.pyplot as plt
import matplotlib
import pandas as pd
from tabulate import tabulate

matplotlib.use("Agg")  # non-interactive backend

from src.config import SCORES_DIR, REPORT_DIR
from src.metrics.composite import aggregate_model_scores


# ── Metric display config ──────────────────────────────────────────────────────
DISPLAY_METRICS = [
    # (key, display_name, higher_is_better, format_str)
    ("faithfulness_score",       "Faithfulness (NLI)",   True,  ".3f"),
    ("wiener_sachtextformel",    "Wiener WS",            False, ".2f"),  # lower = simpler
    ("ws_reduction",             "WS Reduction",         True,  ".2f"),
    ("model_complexity_reduction","Compl. Reduction",    True,  ".3f"),
    ("bertscore_recall",         "BERTScore Recall",     True,  ".3f"),
    ("bertscore_f1",             "BERTScore F1",         True,  ".3f"),
    ("semantic_similarity",      "Semantic Sim.",        True,  ".3f"),
    ("perplexity_normalized",    "Fluency (PPL norm.)",  True,  ".3f"),
    ("fluency_rating",           "Fluency (Judge 1-5)",  True,  ".2f"),
    ("composite_score",          "Composite Score",      True,  ".3f"),
]

RADAR_METRICS = [
    ("faithfulness_norm",  "Faithfulness"),
    ("simplicity_norm",    "Simplizität"),
    ("meaning_norm",       "Bedeutung"),
    ("fluency_norm",       "Flüssigkeit"),
]

# These norm keys are added to DISPLAY_METRICS for radar chart access
_NORM_METRICS = [
    ("faithfulness_norm",  "Faithfulness (norm.)", True, ".3f"),
    ("simplicity_norm",    "Simplizität (norm.)",  True, ".3f"),
    ("meaning_norm",       "Bedeutung (norm.)",    True, ".3f"),
    ("fluency_norm",       "Flüssigkeit (norm.)",  True, ".3f"),
]


def load_scores(path: Path) -> dict[str, list[dict]]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_summary_df(all_scores: dict[str, list[dict]]) -> pd.DataFrame:
    """Build a summary DataFrame with mean ± std per model per metric."""
    rows = []
    for col, records in all_scores.items():
        label = col.replace("_simplified", "").replace("_", " ").title()
        row = {"Model": label}

        for key, display_name, _, fmt in DISPLAY_METRICS + _NORM_METRICS:
            values = [r[key] for r in records if r.get(key) is not None]
            if values:
                mean = statistics.mean(values)
                std = statistics.stdev(values) if len(values) > 1 else 0.0
                row[display_name] = f"{mean:{fmt}} ± {std:{fmt}}"
                row[f"_{key}_mean"] = mean  # hidden numeric for sorting/plotting
                row[f"_{key}_std"] = std
            else:
                row[display_name] = "N/A"

        rows.append(row)

    return pd.DataFrame(rows)


def save_results_table(df: pd.DataFrame, output_path: Path) -> None:
    """Save human-readable summary table as Markdown."""
    display_cols = ["Model"] + [name for _, name, _, _ in DISPLAY_METRICS if name in df.columns]
    display_df = df[display_cols].copy()

    md = tabulate(display_df, headers="keys", tablefmt="pipe", showindex=False)

    content = f"""# LLM Evaluation Results: Einfache Sprache (DEtect Extension)

## Aggregated Scores (mean ± std, n=100 texts)

{md}

## Dimension Weights
| Dimension | Weight |
|---|---|
| Faithfulness (NLI-based) | 25% |
| Simplizität (Wiener WS, normalized) | 30% |
| Bedeutungserhalt (BERTScore F1) | 25% |
| Flüssigkeit (Perplexity / LLM Judge) | 20% |

## Notes
- **Wiener Sachtextformel**: Lower = simpler (Schuljahrniveau). Einfache Sprache target: ~6–8.
- **WS Reduction**: source WS minus simplified WS (positive = simplified is easier).
- **Faithfulness**: Fraction of simplified sentences entailed by original (NLI-based).
  Lower scores indicate hallucinated content.
- **BERTScore Recall**: Low recall indicates content from source was dropped (omission).
- **Fluency**: Normalized perplexity via German GPT-2 (or LLM judge 1–5 if unavailable).
- **Composite Score**: Weighted combination of all four dimensions (0–1).

## Comparison to DEtect
DEtect (Korobeynikova et al., 2025) evaluates Simplizität + Bedeutungserhalt + Flüssigkeit
at sentence level on news domain. This framework adds **Faithfulness/Hallucination** as an
explicit fourth dimension and operates at document level on counseling domain texts.
"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    print(f"[OK] Summary table → {output_path}")


def plot_bar_charts(df: pd.DataFrame, figures_dir: Path) -> None:
    """Bar chart for each metric comparing all models."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    models = df["Model"].tolist()

    for key, display_name, higher_better, fmt in DISPLAY_METRICS:
        mean_col = f"_{key}_mean"
        std_col = f"_{key}_std"
        if mean_col not in df.columns:
            continue

        means = df[mean_col].tolist()
        stds = [df[std_col].iloc[i] if std_col in df.columns else 0 for i in range(len(df))]

        fig, ax = plt.subplots(figsize=(max(6, len(models) * 1.5), 4))
        colors = ["#2196F3" if higher_better else "#FF5722"] * len(models)
        bars = ax.bar(models, means, yerr=stds, capsize=5, color=colors, alpha=0.8)

        ax.set_title(f"{display_name}", fontsize=13, fontweight="bold")
        ax.set_ylabel(display_name)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=20, ha="right", fontsize=9)
        ax.grid(axis="y", alpha=0.3)

        direction = "↑ higher = better" if higher_better else "↓ lower = better"
        ax.set_xlabel(direction, fontsize=8, color="gray")

        plt.tight_layout()
        fig_path = figures_dir / f"{key}.png"
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close()

    print(f"[OK] Bar charts → {figures_dir}/")


def plot_radar_chart(df: pd.DataFrame, figures_dir: Path) -> None:
    """Radar chart comparing all 4 normalized dimensions across models."""
    import numpy as np

    radar_keys = [k for k, _ in RADAR_METRICS]
    radar_labels = [label for _, label in RADAR_METRICS]
    N = len(radar_keys)

    # Check we have the data
    available = [k for k in radar_keys if f"_{k}_mean" in df.columns]
    if len(available) < 2:
        print("[WARN] Not enough radar dimensions available, skipping radar chart")
        return

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    colors = plt.cm.tab10.colors

    for i, (_, row) in enumerate(df.iterrows()):
        values = [row.get(f"_{k}_mean", 0.5) or 0.5 for k in radar_keys]
        values += values[:1]

        ax.plot(angles, values, "o-", linewidth=2, color=colors[i % len(colors)], label=row["Model"])
        ax.fill(angles, values, alpha=0.1, color=colors[i % len(colors)])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(radar_labels, size=11)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], size=8)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)
    ax.set_title("Einfache Sprache Quality Dimensions\n(normalized, higher = better)", size=12, pad=20)

    plt.tight_layout()
    fig_path = figures_dir / "radar_comparison.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Radar chart → {fig_path}")


def main():
    scores_path = SCORES_DIR / "all_scores.json"
    if not scores_path.exists():
        print("[ERROR] all_scores.json not found. Run 03_evaluate.py first.")
        sys.exit(1)

    print("=" * 60)
    print("Step 04: Generate evaluation report")
    print("=" * 60)

    all_scores = load_scores(scores_path)

    # Save full per-text CSV
    all_rows = []
    for col, records in all_scores.items():
        for r in records:
            r["model"] = col.replace("_simplified", "")
            all_rows.append(r)

    full_df = pd.DataFrame(all_rows)
    csv_path = REPORT_DIR / "results_table.csv"
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"[OK] Full results → {csv_path}")

    # Build summary
    summary_df = build_summary_df(all_scores)

    # Markdown table
    save_results_table(summary_df, REPORT_DIR / "results_summary.md")

    # Figures
    figures_dir = REPORT_DIR / "figures"
    plot_bar_charts(summary_df, figures_dir)
    plot_radar_chart(summary_df, figures_dir)

    print("\n[DONE] Report generated in", REPORT_DIR)


if __name__ == "__main__":
    main()
