#!/usr/bin/env python
"""Statistische Härtung der vorhandenen Ergebnisse.

Berechnet:
  A) Krippendorff's α (ordinal) über die 4 einbezogenen Rater (Scenario 177)
  B) Bootstrap-CIs für die zentralen per-Item-ρ (GPT naive 100 Items,
     Format-Vergleich 20 Items sofern Scores vorliegen)
  C) Paarweise IRR-Matrix (Spearman, gemittelt über gemeinsame Items)

Output: outputs/report/statistics.md
"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.stats import bootstrap_ci_mean, krippendorff_alpha_ordinal
from src.config import REPORT_DIR, SCORES_DIR

BASE = Path(__file__).parent.parent
BUCKET = {"Gut": 0, "Mittel": 1, "Schlecht": 2}
RATERS = ["rater_1", "rater_2", "rater_3", "rater_4"]


def load_human():
    with open(BASE / "scenario-177-results.json") as f:
        s177 = json.load(f)
    per_rater = defaultdict(dict)
    for r in s177["results"]:
        if r["type"] != "ranking" or r["username"] not in RATERS:
            continue
        q = 24 - (BUCKET[r["bucket"]] * 10 + r["ranking_value"])
        per_rater[r["username"]][(r["item_id"], r["feature_id"])] = q
    return per_rater


def krippendorff_over_raters(per_rater):
    units = sorted({k for rd in per_rater.values() for k in rd})
    mat = np.full((len(RATERS), len(units)), np.nan)
    for i, rater in enumerate(RATERS):
        for j, u in enumerate(units):
            if u in per_rater[rater]:
                mat[i, j] = per_rater[rater][u]
    return krippendorff_alpha_ordinal(mat), len(units)


def pairwise_irr(per_rater):
    rows = []
    for i, ra in enumerate(RATERS):
        for rb in RATERS[i + 1:]:
            common = set(per_rater[ra]) & set(per_rater[rb])
            by_item = defaultdict(list)
            for k in common:
                by_item[k[0]].append(k)
            rhos = []
            for item, keys in by_item.items():
                if len(keys) != 5:
                    continue
                a = [per_rater[ra][k] for k in keys]
                b = [per_rater[rb][k] for k in keys]
                rho, _ = spearmanr(a, b)
                if rho == rho:
                    rhos.append(rho)
            if rhos:
                mean, lo, hi = bootstrap_ci_mean(rhos)
                rows.append((ra, rb, mean, lo, hi, len(rhos)))
    return rows


def gpt_naive_rhos(per_rater):
    """Per-Item-ρ des GPT-naive-Laufs (rekonstruiert wie im Report)."""
    human = {}
    agg = defaultdict(list)
    for rd in per_rater.values():
        for k, v in rd.items():
            agg[k].append(v)
    human = {k: statistics.mean(v) for k, v in agg.items()}

    f = SCORES_DIR / "position_bias_gpt120b_naive.json"
    if not f.exists():
        return None
    with open(f) as fh:
        naive = json.load(fh)
    rhos = []
    for item_id, pairdict in naive.items():
        wins = defaultdict(int)
        feats = set()
        for p in pairdict.values():
            if not isinstance(p, dict) or "label_map" not in p:
                continue
            inv = {lab: fid for lab, fid in p["label_map"].items()}
            feats.update(inv.values())
            w = p.get("naive_winner") or p.get("winner")
            if w and w in inv:
                wins[inv[w]] += 1
        feats = sorted(feats)
        if len(feats) != 5:
            continue
        j = [wins[ft] / 4 for ft in feats]
        h = [human.get((int(item_id), ft)) for ft in feats]
        if any(x is None for x in h):
            continue
        rho, _ = spearmanr(j, h)
        if rho == rho:
            rhos.append(rho)
    return rhos


def main():
    per_rater = load_human()

    alpha, n_units = krippendorff_over_raters(per_rater)
    irr = pairwise_irr(per_rater)
    rhos = gpt_naive_rhos(per_rater)

    lines = ["# Statistische Härtung (Scenario 177)\n"]
    lines.append(f"## Krippendorff's α (ordinal, 4 Rater)\n")
    lines.append(f"**α = {alpha:.3f}** über {n_units} Feature-Bewertungseinheiten\n")

    lines.append("## Paarweise Inter-Rater-Korrelation (Spearman, Bootstrap-95%-CI)\n")
    lines.append("| Rater A | Rater B | mean ρ | 95% CI | n Items |")
    lines.append("|---|---|---|---|---|")
    for ra, rb, mean, lo, hi, n in irr:
        lines.append(f"| {ra} | {rb} | {mean:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {n} |")
    lines.append("")

    if rhos:
        mean, lo, hi = bootstrap_ci_mean(rhos)
        lines.append("## GPT-OSS-120B Pairwise (naive, 100 Items)\n")
        lines.append(f"mean ρ = **{mean:+.3f}**, Bootstrap-95%-CI **[{lo:+.3f}, {hi:+.3f}]**, n={len(rhos)}\n")

    out = REPORT_DIR / "statistics.md"
    out.write_text("\n".join(lines))
    print(f"[OK] → {out}")
    print(f"alpha={alpha:.3f}")
    if rhos:
        print(f"GPT naive: {mean:+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
