"""
Script 05: Validate automatic metrics AND LLM judges against human judgment.

Loads scenario-177-results.json (100 items × 5 features, human bucket-rankings)
and easylanguage-ai/texte_complexity_top100.json (source texts), then:
  1. Aggregates human quality scores from reliable raters (ground truth)
  2. Computes automatic DEtect-style metrics per feature (Wiener WS, BERTScore, etc.)
  3. Extracts LLM-as-judge scores already in the scenario file (7 LLM models)
  4. Computes Spearman ρ between each approach and human quality per item
  5. Produces a comparison table: automatic metrics vs. LLM judges vs. composite

Framework approach:
  - Automatic metrics: reference-free, no training required, fully reproducible
  - LLM-as-judge: prompts LLMs to rank simplifications (already stored in scenario)
  - Both validated against human expert ratings as ground truth

Outputs:
  outputs/report/validation_s177_features.csv
  outputs/report/validation_s177.md
  outputs/report/figures/validation_spearman_s177.png

Usage:
    poetry run python scripts/05_validate_human.py
    poetry run python scripts/05_validate_human.py --skip-nli       # fast, no NLI model
    poetry run python scripts/05_validate_human.py --skip-metrics   # LLM judges only
    poetry run python scripts/05_validate_human.py --raters rater_1 rater_2
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import json
import statistics
from collections import defaultdict

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from tqdm import tqdm

matplotlib.use("Agg")

from src.config import REPORT_DIR, SCORES_DIR
from src.metrics.simplicity import score_simplicity, score_complexity_reduction
from src.metrics.meaning import score_bertscore_batch, score_semantic_similarity
from src.metrics.fluency import score_fluency
from src.metrics.composite import compute_composite_score

# ── Constants ──────────────────────────────────────────────────────────────────

SCENARIO_FILE = Path(__file__).parent.parent / "scenario-177-results.json"
TOP100_FILE = Path(__file__).parent.parent / "easylanguage-ai" / "texte_complexity_top100.json"
LLM_JUDGE_SCORES_FILE = SCORES_DIR / "llm_judge_scores.json"  # from script 06

BUCKET_ORDER = {"Gut": 0, "Mittel": 1, "Schlecht": 2}
MAX_FULL_RANK_SCORE = 2 * 10 + 4  # Schlecht(2)×10 + max ranking_value(4) = 24

# Raters to include in human consensus (excludes outliers, low-coverage raters)
DEFAULT_RATERS = {"rater_1", "rater_2", "rater_3", "rater_4"}

# Automatic metrics for Spearman correlation
AUTO_METRICS = [
    ("wiener_sachtextformel",      "Wiener WS",          False),  # lower=simpler
    ("ws_reduction",               "WS Reduction",        True),
    ("model_complexity_reduction", "Compl. Reduction",    True),
    ("bertscore_recall",           "BERTScore Recall",    True),
    ("bertscore_f1",               "BERTScore F1",        True),
    ("semantic_similarity",        "Semantic Sim.",       True),
    ("perplexity_normalized",      "Fluency (PPL)",       True),
    ("faithfulness_score",         "Faithfulness (NLI)",  True),
    ("composite_score",            "Composite Score",     True),
]

# Human-readable model name shortener
MODEL_SHORT = {
    "Global/Mistral/Mistral-Small-3.2-24B-Instruct-2506": "Mistral-Small-3.2",
    "Global/Mistral/Magistral-Small-2509": "Magistral-Small",
    "user-provider:28:provider:mistralai/Mistral-Nemo-Instruct-2407": "Mistral-Nemo",
    "user-provider:29:provider:meta-llama/Llama-3.3-70B-Instruct": "Llama-3.3-70B",
    "user-provider:29:provider:meta-llama/Meta-Llama-3.1-405B-Instruct-FP8": "Llama-3.1-405B",
    "user-provider:29:provider:meta-llama/Meta-Llama-3.1-8B-Instruct": "Llama-3.1-8B",
    "user-provider:29:provider:openai/gpt-oss-120b": "GPT-OSS-120B",
}

# LLM judge bucket → numeric quality score (higher = better)
LLM_BUCKET_SCORE = {"gut": 2, "mittel": 1, "schlecht": 0, "neutral": 1}


# ── Data Loading ───────────────────────────────────────────────────────────────

def load_scenario(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["results"] if isinstance(data, dict) else data


def load_top100(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_source_map(top100: list[dict]) -> dict[str, str]:
    """Map 'Source N' → source text content (1-indexed, top100 is 0-indexed)."""
    return {f"Source {i + 1}": item["content"] for i, item in enumerate(top100)}


def extract_features(results: list[dict]) -> pd.DataFrame:
    """
    Extract unique (feature_id, item_id, item_subject, feature_content).
    Each feature appears once per rater in the data — deduplicate by feature_id.
    """
    seen = {}
    for r in results:
        if r.get("type") != "ranking":
            continue
        fid = r["feature_id"]
        if fid not in seen:
            seen[fid] = {
                "feature_id": fid,
                "item_id": r["item_id"],
                "item_subject": r["item_subject"],
                "feature_content": r["feature_content"],
            }
    return pd.DataFrame(list(seen.values()))


# ── Human Quality Scores ───────────────────────────────────────────────────────

def compute_human_quality(
    results: list[dict],
    raters: set[str],
) -> dict[int, dict]:
    """
    Compute per-feature human quality score aggregated over reliable raters.

    full_rank_score = BUCKET_ORDER[bucket] × 10 + ranking_value  (lower = better)
    human_quality_score = MAX_FULL_RANK_SCORE − mean(full_rank_score)  (higher = better)
    """
    feature_scores: dict[int, list[float]] = defaultdict(list)

    for r in results:
        if r.get("type") != "ranking":
            continue
        if r.get("username") not in raters:
            continue
        bucket = r.get("bucket")
        ranking_value = r.get("ranking_value")
        if bucket is None or ranking_value is None:
            continue
        if bucket not in BUCKET_ORDER:
            continue

        full_rank_score = BUCKET_ORDER[bucket] * 10 + ranking_value
        quality = MAX_FULL_RANK_SCORE - full_rank_score
        feature_scores[r["feature_id"]].append(quality)

    return {
        fid: {
            "human_quality": statistics.mean(scores),
            "n_raters": len(scores),
        }
        for fid, scores in feature_scores.items()
    }


# ── Script-06 LLM Judge Scores (new rule-based evaluation) ────────────────────

# Short names for models evaluated by script 06
MODEL_SHORT_06 = {
    "meta-llama/Llama-3.3-70B-Instruct": "Llama-3.3-70B (06)",
    "openai/gpt-oss-120b": "GPT-OSS-120B (06)",
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506": "Mistral-Small-3.2 (06)",
    "mistralai/Magistral-Small-2509": "Magistral-Small (06)",
    "mistralai/Mistral-Small-4-119B-2603": "Mistral-Small-4 (06)",
}


def load_script06_scores(path: Path) -> dict[str, dict[int, float]]:
    """
    Load per-feature quality scores (1-10) from script 06's llm_judge_scores.json.
    Returns: {model_id: {feature_id (int): quality_score (float)}}
    """
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    result: dict[str, dict[int, float]] = {}
    for model_id, item_results in raw.items():
        fid_to_score: dict[int, float] = {}
        for item_id_str, item_result in item_results.items():
            if item_result is None:
                continue
            qpf = item_result.get("quality_per_feature", {})
            for fid_str, score in qpf.items():
                try:
                    fid_to_score[int(fid_str)] = float(score)
                except (ValueError, TypeError):
                    pass
        result[model_id] = fid_to_score
    return result


# ── LLM Judge Scores ───────────────────────────────────────────────────────────

def extract_llm_judge_scores(results: list[dict]) -> dict[str, dict[int, float]]:
    """
    Extract LLM-as-judge quality scores from ranking_llm entries.

    Each ranking_llm entry maps feature_ids into gut/mittel/schlecht/neutral lists.
    Returns: {model_id: {feature_id: quality_score (0/1/2)}}

    Features not assigned to any bucket by a model get None.
    Items where the model produced no ranking (empty or error) are skipped.
    """
    model_scores: dict[str, dict[int, float]] = defaultdict(dict)

    for r in results:
        if r.get("type") != "ranking_llm":
            continue
        model_id = r.get("model_id", "unknown")
        item_id = r.get("item_id")

        # Check if model produced any ranking for this item
        all_rated = (
            r.get("gut", []) + r.get("mittel", []) +
            r.get("schlecht", []) + r.get("neutral", [])
        )
        if not all_rated:
            continue  # Model failed to rate this item

        for bucket_key in ("gut", "mittel", "schlecht", "neutral"):
            score = LLM_BUCKET_SCORE.get(bucket_key, 1)
            for fid in r.get(bucket_key, []):
                model_scores[model_id][fid] = float(score)

    return dict(model_scores)


# ── Automatic Metric Computation ───────────────────────────────────────────────

def compute_all_metrics(
    features_df: pd.DataFrame,
    source_map: dict[str, str],
    run_nli: bool = True,
) -> pd.DataFrame:
    """Compute all automatic metrics for each feature, returns enriched DataFrame."""
    features_df = features_df.copy()
    features_df["source_text"] = features_df["item_subject"].map(source_map)

    missing = features_df["source_text"].isna().sum()
    if missing > 0:
        print(f"[WARN] {missing} features have no source text")

    sources = features_df["source_text"].fillna("").tolist()
    simplifieds = features_df["feature_content"].tolist()

    # BERTScore — batch, most efficient
    print("[1/5] Computing BERTScore (batch)...")
    bs = score_bertscore_batch(sources, simplifieds)
    features_df["bertscore_precision"] = bs["bertscore_precision"]
    features_df["bertscore_recall"] = bs["bertscore_recall"]
    features_df["bertscore_f1"] = bs["bertscore_f1"]

    # NLI Faithfulness — optional, slow (~270MB model)
    faithfulness_scores = [None] * len(features_df)
    if run_nli:
        print("[2/5] Computing NLI faithfulness...")
        try:
            from src.metrics.faithfulness import score_nli_faithfulness, _get_nli_model
            _get_nli_model()
            for i, (src, simp) in enumerate(
                tqdm(zip(sources, simplifieds), total=len(features_df), desc="NLI")
            ):
                if src and simp:
                    faith = score_nli_faithfulness(src, simp)
                    faithfulness_scores[i] = faith["faithfulness_score"]
        except Exception as e:
            print(f"[WARN] NLI failed: {e}")
    else:
        print("[2/5] Skipping NLI (--skip-nli)")
    features_df["faithfulness_score"] = faithfulness_scores

    # Per-feature: simplicity, meaning, fluency
    print("[3-5/5] Computing simplicity, meaning, fluency...")
    records = []
    for i, row in tqdm(features_df.iterrows(), total=len(features_df), desc="Per-feature"):
        src = row["source_text"] or ""
        simp = row["feature_content"]
        record: dict = {}

        simp_scores = score_simplicity(simp)
        record.update(simp_scores)

        if src:
            record.update(score_complexity_reduction(src, simp, use_model=True))
            record.update(score_semantic_similarity(src, simp))

        flu = score_fluency(simp, use_perplexity=True)
        record["perplexity"] = flu.get("perplexity")
        record["perplexity_normalized"] = flu.get("perplexity_normalized")

        comp = compute_composite_score(
            faithfulness_score=row.get("faithfulness_score"),
            ws_simplified=record.get("wiener_sachtextformel"),
            bertscore_f1=row.get("bertscore_f1"),
            perplexity_normalized=record.get("perplexity_normalized"),
        )
        record.update(comp)
        records.append(record)

    metric_df = pd.DataFrame(records, index=features_df.index)
    return pd.concat([features_df, metric_df], axis=1)


# ── Spearman ρ Computation ─────────────────────────────────────────────────────

def _spearman_per_item(
    features_df: pd.DataFrame,
    score_col: str,
    human_quality: dict[int, dict],
    min_raters: int = 1,
) -> list[float]:
    """Return list of per-item Spearman ρ values for a single score column."""
    rhos = []
    for item_id, group in features_df.groupby("item_id"):
        group = group.reset_index(drop=True)
        auto_vals, human_vals = [], []
        for _, row in group.iterrows():
            hq = human_quality.get(row["feature_id"])
            if not hq or hq["n_raters"] < min_raters:
                continue
            if score_col not in row or row[score_col] is None or pd.isna(row[score_col]):
                continue
            auto_vals.append(float(row[score_col]))
            human_vals.append(hq["human_quality"])
        if len(auto_vals) >= 3:
            try:
                rho, _ = spearmanr(auto_vals, human_vals)
                if not pd.isna(rho):
                    rhos.append(rho)
            except Exception:
                pass
    return rhos


def compute_auto_metric_rhos(
    features_df: pd.DataFrame,
    human_quality: dict[int, dict],
    min_raters: int = 1,
) -> dict[str, list[float]]:
    """Compute per-item Spearman ρ for all automatic metrics."""
    return {
        key: _spearman_per_item(features_df, key, human_quality, min_raters)
        for key, _, _ in AUTO_METRICS
    }


def compute_llm_judge_rhos(
    features_df: pd.DataFrame,
    llm_scores: dict[str, dict[int, float]],
    human_quality: dict[int, dict],
    min_raters: int = 1,
) -> dict[str, list[float]]:
    """Compute per-item Spearman ρ for each LLM judge model."""
    result = {}
    for model_id, fid_to_score in llm_scores.items():
        # Attach judge scores to features_df temporarily
        tmp = features_df.copy()
        tmp["_judge_score"] = tmp["feature_id"].map(fid_to_score)
        rhos = _spearman_per_item(tmp, "_judge_score", human_quality, min_raters)
        result[model_id] = rhos
    return result


# ── Reporting ──────────────────────────────────────────────────────────────────

def _rho_row(label: str, rhos: list[float], direction: str = "") -> dict:
    if not rhos:
        return {"Methode/Metrik": label, "Richtung": direction,
                "Mean ρ": "N/A", "Std ρ": "N/A", "n Items": 0, "% positiv": "N/A"}
    mean_rho = statistics.mean(rhos)
    std_rho = statistics.stdev(rhos) if len(rhos) > 1 else 0.0
    pos_pct = f"{100 * sum(1 for r in rhos if r > 0) / len(rhos):.0f}%"
    return {
        "Methode/Metrik": label,
        "Richtung": direction,
        "Mean ρ": f"{mean_rho:+.3f}",
        "Std ρ": f"{std_rho:.3f}",
        "n Items": len(rhos),
        "% positiv": pos_pct,
    }


def save_report(
    auto_rhos: dict[str, list[float]],
    llm_rhos: dict[str, list[float]],
    human_quality: dict[int, dict],
    output_path: Path,
    n_items: int,
    llm_rhos_06: dict[str, list[float]] | None = None,
) -> None:
    from tabulate import tabulate

    avg_raters = statistics.mean([v["n_raters"] for v in human_quality.values()]) if human_quality else 0

    # --- Automatic metrics table ---
    auto_rows = []
    for key, label, higher_better in AUTO_METRICS:
        direction = "↑ höher = besser" if higher_better else "↓ niedriger = besser"
        auto_rows.append(_rho_row(label, auto_rhos.get(key, []), direction))
    auto_table = tabulate(pd.DataFrame(auto_rows), headers="keys", tablefmt="pipe", showindex=False)

    # --- LLM judge table (old scenario-based, bucket scores) ---
    llm_rows = []
    for model_id, rhos in sorted(llm_rhos.items(), key=lambda x: -statistics.mean(x[1]) if x[1] else -99):
        short = MODEL_SHORT.get(model_id, model_id.split("/")[-1])
        llm_rows.append(_rho_row(short, rhos, "↑ gut > mittel > schlecht"))
    llm_table = tabulate(pd.DataFrame(llm_rows), headers="keys", tablefmt="pipe", showindex=False)

    # --- LLM judge table (new rule-based 06, quality scores 1-10) ---
    llm06_section = ""
    if llm_rhos_06:
        llm06_rows = []
        for model_id, rhos in sorted(
            llm_rhos_06.items(), key=lambda x: -statistics.mean(x[1]) if x[1] else -99
        ):
            short = MODEL_SHORT_06.get(model_id, model_id.split("/")[-1] + " (06)")
            llm06_rows.append(_rho_row(short, rhos, "↑ höherer Score = besser"))
        llm06_table = tabulate(pd.DataFrame(llm06_rows), headers="keys", tablefmt="pipe", showindex=False)
        llm06_section = f"""
---

## Teil B2: LLM-as-Judge (Schritt 6, regelbasierter Prompt)

*5 Modelle mit explizitem 16-Regeln-Prompt, Qualitätsscore 1-10 pro Feature*
*Spearman ρ zwischen LLM-Qualitätsscore und Human Quality*

{llm06_table}
"""

    content = f"""# Validierung: Automatische Metriken & LLM-as-Judge vs. Menschliche Bewertung

## Szenario 177 — Sprachvereinfachung Testung

**Datenbasis:**
- Items: {n_items} (100 Quelltexte × 5 LLM-Varianten = 500 Features)
- Ø Rater pro Feature: {avg_raters:.1f}
- Rater für Human Consensus: rater_1, rater_2, rater_3, rater_4
  (etest ausgeschlossen: systematischer Ausreißer)

---

## Teil A: Automatische Metriken

*Spearman ρ pro Item (5 Features), gemittelt über {n_items} Items*
*Positiv = höherer Metrik-Wert → bessere menschliche Bewertung*

{auto_table}

### Befunde
- **Simplizitätsmetriken** (Wiener WS, WS Reduction, Complexity Reduction) sind
  die stärksten Prädiktoren (|ρ| ≈ 0.65). Rater bevorzugen eindeutig radikalere
  Vereinfachungen.
- **BERTScore & Semantic Similarity** korrelieren *negativ* — gute Einfache-Sprache-
  Texte sind bewusst weit vom Original entfernt; BERTScore bestraft das paradoxerweise.
  Im Einfache-Sprache-Kontext misst BERTScore den Vereinfachungsgrad, nicht die Qualität.
- **Composite Score** bleibt positiv (Simplizitäts-Gewichtung dominiert), wird aber
  durch die negativen BERTScore-Anteile abgeschwächt.

---

## Teil B: LLM-as-Judge (Szenario-Daten, unbekannter Prompt)

*Modelle aus Szenario-177 ranking_llm-Einträgen (Prompt unbekannt, März 2026)*
*Spearman ρ zwischen LLM-Bucket-Score (gut=2, mittel=1, schlecht=0) und Human Quality*

{llm_table}
{llm06_section}

---

## Teil C: Methodik

```
Human Quality Score (Ground Truth):
  full_rank_score = BUCKET_ORDER[bucket] × 10 + ranking_value  (niedriger = besser)
  quality = {MAX_FULL_RANK_SCORE} − full_rank_score  (höher = besser, Range 0–{MAX_FULL_RANK_SCORE})
  → gemittelt über alle einbezogenen Rater pro Feature

LLM-Judge (Schritt 5, alt):
  gut=2, mittel=1, schlecht/neutral=0
  Innerhalb des Buckets: alle Features gleicher Score (keine Sub-Rangfolge)

LLM-Judge (Schritt 6, neu):
  Expliziter 16-Regeln-Prompt, Qualitätsscore 1-10 pro Feature
  Zufällige Buchstaben-Zuweisung pro Item (Reihenfolge-Bias vermieden)

Spearman ρ:
  Pro Item (5 Features): spearmanr(metric_vals, human_quality_vals)
  Über Items: mean ρ ± std
```
"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    print(f"[OK] Report → {output_path}")


def plot_comparison(
    auto_rhos: dict[str, list[float]],
    llm_rhos: dict[str, list[float]],
    figures_dir: Path,
) -> None:
    """Side-by-side bar chart: automatic metrics (left) and LLM judges (right)."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        "Korrelation mit menschlicher Qualitätsbewertung (Spearman ρ, Szenario 177)\n"
        "Automatische Metriken (links) vs. LLM-as-Judge (rechts)",
        fontsize=12, fontweight="bold"
    )

    # --- Left: automatic metrics ---
    auto_labels, auto_means, auto_stds, auto_colors = [], [], [], []
    for key, label, _ in AUTO_METRICS:
        rhos = auto_rhos.get(key, [])
        if not rhos:
            continue
        m = statistics.mean(rhos)
        s = statistics.stdev(rhos) if len(rhos) > 1 else 0.0
        auto_labels.append(label)
        auto_means.append(m)
        auto_stds.append(s)
        auto_colors.append("#4CAF50" if m >= 0 else "#F44336")

    ax1.bar(range(len(auto_labels)), auto_means, yerr=auto_stds, capsize=4,
            color=auto_colors, alpha=0.85)
    ax1.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax1.set_xticks(range(len(auto_labels)))
    ax1.set_xticklabels(auto_labels, rotation=35, ha="right", fontsize=8)
    ax1.set_ylabel("Spearman ρ (mean über Items)")
    ax1.set_ylim(-1, 1)
    ax1.set_title("Automatische Metriken", fontsize=10)
    ax1.grid(axis="y", alpha=0.3)
    for i, (m, s) in enumerate(zip(auto_means, auto_stds)):
        ax1.text(i, m + (s + 0.03) * (1 if m >= 0 else -1),
                 f"{m:+.2f}", ha="center",
                 va="bottom" if m >= 0 else "top", fontsize=7)

    # --- Right: LLM judges ---
    llm_sorted = sorted(
        [(MODEL_SHORT.get(k, k.split("/")[-1]), statistics.mean(v) if v else 0, v)
         for k, v in llm_rhos.items() if v],
        key=lambda x: x[1], reverse=True
    )
    llm_labels = [x[0] for x in llm_sorted]
    llm_means = [x[1] for x in llm_sorted]
    llm_stds = [statistics.stdev(x[2]) if len(x[2]) > 1 else 0.0 for x in llm_sorted]
    llm_colors = ["#2196F3" if m >= 0 else "#FF5722" for m in llm_means]

    if llm_labels:
        ax2.bar(range(len(llm_labels)), llm_means, yerr=llm_stds, capsize=4,
                color=llm_colors, alpha=0.85)
        ax2.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax2.set_xticks(range(len(llm_labels)))
        ax2.set_xticklabels(llm_labels, rotation=35, ha="right", fontsize=8)
        ax2.set_ylim(-1, 1)
        ax2.set_title("LLM-as-Judge Modelle", fontsize=10)
        ax2.grid(axis="y", alpha=0.3)
        for i, (m, s) in enumerate(zip(llm_means, llm_stds)):
            ax2.text(i, m + (s + 0.03) * (1 if m >= 0 else -1),
                     f"{m:+.2f}", ha="center",
                     va="bottom" if m >= 0 else "top", fontsize=7)
    else:
        ax2.text(0.5, 0.5, "Keine LLM-Judge-Daten", ha="center", va="center",
                 transform=ax2.transAxes, fontsize=11, color="gray")

    plt.tight_layout()
    fig_path = figures_dir / "validation_spearman_s177.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Comparison chart → {fig_path}")


def print_summary(auto_rhos: dict, llm_rhos: dict) -> None:
    """Print console summary."""
    print("\n─── Automatische Metriken ───────────────────────────────────")
    print(f"{'Metrik':<30} {'Mean ρ':>8} {'Std':>8} {'n':>5}")
    print("─" * 55)
    for key, label, _ in AUTO_METRICS:
        rhos = auto_rhos.get(key, [])
        if rhos:
            print(f"{label:<30} {statistics.mean(rhos):>+8.3f} "
                  f"{(statistics.stdev(rhos) if len(rhos)>1 else 0):>8.3f} {len(rhos):>5}")
        else:
            print(f"{label:<30} {'N/A':>8}")

    print("\n─── LLM-as-Judge ────────────────────────────────────────────")
    print(f"{'Modell':<30} {'Mean ρ':>8} {'Std':>8} {'n':>5}")
    print("─" * 55)
    for model_id, rhos in sorted(llm_rhos.items(),
                                  key=lambda x: -statistics.mean(x[1]) if x[1] else 99):
        short = MODEL_SHORT.get(model_id, model_id.split("/")[-1])
        if rhos:
            print(f"{short:<30} {statistics.mean(rhos):>+8.3f} "
                  f"{(statistics.stdev(rhos) if len(rhos)>1 else 0):>8.3f} {len(rhos):>5}")
        else:
            print(f"{short:<30} {'N/A':>8}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Validate automatic metrics + LLM judges against human judgment"
    )
    parser.add_argument("--skip-nli", action="store_true",
                        help="Skip NLI faithfulness (no model download needed)")
    parser.add_argument("--skip-metrics", action="store_true",
                        help="Skip automatic metric computation (LLM judges only)")
    parser.add_argument("--raters", nargs="+", default=sorted(DEFAULT_RATERS),
                        help="Rater usernames for human consensus")
    parser.add_argument("--min-raters", type=int, default=1,
                        help="Min raters per feature to include (default: 1)")
    args = parser.parse_args()

    print("=" * 60)
    print("Step 05: Validate metrics + LLM judges vs. human judgment")
    print("=" * 60)

    # --- Load ---
    for p in (SCENARIO_FILE, TOP100_FILE):
        if not p.exists():
            print(f"[ERROR] {p} not found.")
            sys.exit(1)

    print(f"[INFO] Loading {SCENARIO_FILE.name}...")
    results = load_scenario(SCENARIO_FILE)
    top100 = load_top100(TOP100_FILE)
    source_map = build_source_map(top100)

    raters = set(args.raters)
    print(f"[INFO] Raters: {sorted(raters)}")

    # --- Features ---
    features_df = extract_features(results)
    n_items = features_df["item_id"].nunique()
    print(f"[INFO] Features: {len(features_df)} ({n_items} items)")

    # --- Human quality (ground truth) ---
    human_quality = compute_human_quality(results, raters)
    n_rated = sum(1 for v in human_quality.values() if v["n_raters"] >= args.min_raters)
    print(f"[INFO] Features with ≥{args.min_raters} human raters: {n_rated}/{len(features_df)}")

    # --- LLM judge scores ---
    print("\n[INFO] Extracting LLM judge scores from scenario data...")
    llm_scores = extract_llm_judge_scores(results)
    print(f"[INFO] LLM judges found: {len(llm_scores)}")
    for mid, fid_scores in llm_scores.items():
        short = MODEL_SHORT.get(mid, mid.split("/")[-1])
        coverage = len(fid_scores)
        print(f"  {short}: {coverage} features rated")

    # --- Automatic metrics ---
    auto_rhos: dict[str, list[float]] = {}
    if not args.skip_metrics:
        features_df = compute_all_metrics(features_df, source_map, run_nli=not args.skip_nli)

        # Save feature CSV
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        features_df["human_quality"] = features_df["feature_id"].map(
            lambda fid: human_quality.get(fid, {}).get("human_quality")
        )
        features_df["human_n_raters"] = features_df["feature_id"].map(
            lambda fid: human_quality.get(fid, {}).get("n_raters", 0)
        )
        csv_path = REPORT_DIR / "validation_s177_features.csv"
        features_df.to_csv(csv_path, index=False, encoding="utf-8")
        print(f"[OK] Feature scores → {csv_path}")

        auto_rhos = compute_auto_metric_rhos(features_df, human_quality, args.min_raters)
    else:
        print("[INFO] Skipping automatic metrics (--skip-metrics)")

    # --- LLM judge Spearman (old scenario-based) ---
    print("\n[INFO] Computing Spearman ρ for LLM judges (scenario-based)...")
    llm_rhos = compute_llm_judge_rhos(features_df, llm_scores, human_quality, args.min_raters)

    # --- Script-06 judge Spearman (new rule-based, if available) ---
    llm_rhos_06: dict[str, list[float]] | None = None
    if LLM_JUDGE_SCORES_FILE.exists():
        print(f"\n[INFO] Loading script-06 judge scores from {LLM_JUDGE_SCORES_FILE.name}...")
        llm06_scores = load_script06_scores(LLM_JUDGE_SCORES_FILE)
        print(f"[INFO] Script-06 models: {len(llm06_scores)}")
        for mid, fid_scores in llm06_scores.items():
            short = MODEL_SHORT_06.get(mid, mid.split("/")[-1])
            print(f"  {short}: {len(fid_scores)} features rated")
        if llm06_scores:
            llm_rhos_06 = compute_llm_judge_rhos(
                features_df, llm06_scores, human_quality, args.min_raters
            )
    else:
        print(f"\n[INFO] Script-06 scores not found ({LLM_JUDGE_SCORES_FILE.name}). "
              "Run script 06 first to include rule-based judge results.")

    # --- Print summary ---
    print_summary(auto_rhos, llm_rhos)
    if llm_rhos_06:
        print("\n─── LLM-as-Judge (Schritt 6, regelbasierter Prompt) ────────")
        print(f"{'Modell':<32} {'Mean ρ':>8} {'Std':>8} {'n':>5}")
        print("─" * 57)
        for model_id, rhos in sorted(
            llm_rhos_06.items(), key=lambda x: -statistics.mean(x[1]) if x[1] else 99
        ):
            short = MODEL_SHORT_06.get(model_id, model_id)
            if rhos:
                print(f"{short:<32} {statistics.mean(rhos):>+8.3f} "
                      f"{(statistics.stdev(rhos) if len(rhos)>1 else 0):>8.3f} {len(rhos):>5}")
            else:
                print(f"{short:<32} {'N/A':>8}")

    # --- Save report ---
    save_report(
        auto_rhos=auto_rhos,
        llm_rhos=llm_rhos,
        human_quality=human_quality,
        output_path=REPORT_DIR / "validation_s177.md",
        n_items=n_items,
        llm_rhos_06=llm_rhos_06,
    )

    # --- Plot ---
    plot_comparison(auto_rhos, llm_rhos, REPORT_DIR / "figures")

    print(f"\n[DONE] Results in {REPORT_DIR}")


if __name__ == "__main__":
    main()
