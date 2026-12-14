#!/usr/bin/env python
"""Definiert die Daten-Splits für die AAAI-Pipeline mit harten Sperren.

  EVAL-100:  Scenario-177-Items (Rang 1–100) — NIE für Training/Kalibrierung
  DEV-100:   Rang 101–200 aus top500 — Kalibrierung/Prompt-Tuning
  TRAIN:     Komplexität ≥ 4.0 minus EVAL/DEV — Trajektorien & DPO
  HUMAN-30:  EVAL-Subset, stratifiziert nach per-Item-ρ des GPT-naive-Laufs

Output: data/splits.json
"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from scipy.stats import spearmanr

BASE = Path(__file__).parent.parent
BUCKET = {"Gut": 0, "Mittel": 1, "Schlecht": 2}
RATERS = {"rater_1", "rater_2", "rater_3", "rater_4"}


def per_item_rho():
    """ρ pro EVAL-Item aus dem GPT-naive-Lauf (für HUMAN-30-Stratifizierung)."""
    with open(BASE / "scenario-177-results.json") as f:
        s177 = json.load(f)
    agg = defaultdict(list)
    for r in s177["results"]:
        if r["type"] != "ranking" or r["username"] not in RATERS:
            continue
        q = 24 - (BUCKET[r["bucket"]] * 10 + r["ranking_value"])
        agg[(r["item_id"], r["feature_id"])].append(q)
    human = {k: statistics.mean(v) for k, v in agg.items()}

    with open(BASE / "outputs" / "scores" / "position_bias_gpt120b_naive.json") as f:
        naive = json.load(f)
    # item_id → source_index mapping über item_subject
    subj = {}
    for r in s177["results"]:
        subj[r["item_id"]] = int(r["item_subject"].split()[-1])  # "Source N" → N

    rho_by_source = {}
    for item_id_s, pairdict in naive.items():
        item_id = int(item_id_s)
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
        h = [human.get((item_id, f)) for f in feats]
        if any(x is None for x in h):
            continue
        rho, _ = spearmanr([wins[f] / 4 for f in feats], h)
        if rho == rho and item_id in subj:
            rho_by_source[subj[item_id]] = rho
    return rho_by_source


def main():
    with open(BASE / "easylanguage-ai" / "texte_complexity_top100.json") as f:
        top100 = json.load(f)
    with open(BASE / "easylanguage-ai" / "texte_complexity_top500.json") as f:
        top500 = json.load(f)
    ge4 = [json.loads(l) for l in open(BASE / "data" / "texte_complexity_ge4.jsonl")]

    eval_ids = [int(t["id"]) for t in top100]
    dev_ids = [int(t["id"]) for t in top500[100:200]]
    blocked = set(eval_ids) | set(dev_ids)
    train_ids = [int(t["id"]) for t in ge4 if int(t["id"]) not in blocked]

    # HUMAN-30: stratifiziert nach ρ-Tertil (je 10 aus low/mid/high)
    rho_by_source = per_item_rho()  # source_index (1-basiert) → ρ
    ranked = sorted(rho_by_source.items(), key=lambda kv: kv[1])
    n = len(ranked)
    tertiles = [ranked[:n // 3], ranked[n // 3:2 * n // 3], ranked[2 * n // 3:]]
    human30_sources = []
    for t in tertiles:
        # deterministisch: jedes k-te Element bis 10 erreicht
        step = max(1, len(t) // 10)
        human30_sources.extend([s for s, _ in t[::step]][:10])
    human30_ids = [eval_ids[s - 1] for s in human30_sources]  # Source N → top100[N-1]

    splits = {
        "eval_100": eval_ids,
        "dev_100": dev_ids,
        "train": train_ids,
        "human_30": human30_ids,
        "human_30_sources": sorted(human30_sources),
        "meta": {
            "eval": "Scenario-177, Rang 1-100 nach Komplexität — NIE für Training",
            "dev": "Rang 101-200 — Kalibrierung/Prompt-Tuning, kein Training",
            "train": f"Komplexität >= 4.0 minus EVAL/DEV (n={len(train_ids)})",
            "human_30": "EVAL-Subset stratifiziert nach GPT-naive per-Item-rho (Tertile)",
        },
    }
    out = BASE / "data" / "splits.json"
    json.dump(splits, open(out, "w"), indent=1)
    print(f"[OK] → {out}")
    print(f"EVAL={len(eval_ids)} DEV={len(dev_ids)} TRAIN={len(train_ids)} HUMAN30={len(human30_ids)}")


if __name__ == "__main__":
    main()
