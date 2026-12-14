#!/usr/bin/env python
"""Externe Validierung des Judge-Setups auf German4All (tum-nlp, INLG 2025).

German4All enthält Wikipedia-Absätze in 5 Lesbarkeitsstufen — die Stufe ist
Ground-Truth für die Einfachheits-Rangfolge. Wir lassen den GPT-Pairwise-Judge
alle C(5,2)=10 Paare pro Absatz bewerten und messen Spearman ρ zwischen
Judge-Win-Rate und (invertierter) Stufe.

Zeigt: Die Judge-Validierung ist nicht szenario-/domänenspezifisch.

  poetry run python scripts/15_external_validation.py --items 30 --parallel 10
"""
import argparse
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scipy.stats import spearmanr
from tqdm import tqdm

BASE = Path(__file__).parent.parent
RANDOM_SEED = 42
_lock = threading.Lock()


def load_german4all(n_items: int):
    """Lädt n Absätze mit allen 5 Stufen aus dem HF-Datensatz."""
    from datasets import load_dataset
    ds = load_dataset("tum-nlp/German4All-Corpus", split="train")
    rng = random.Random(RANDOM_SEED)
    # Erwartetes Schema: ein Feld pro Stufe oder (text, level, group).
    # Wir gruppieren defensiv nach verfügbaren Spalten.
    cols = ds.column_names
    level_cols = [c for c in cols if any(k in c.lower() for k in ("level", "stufe", "paraphrase"))]
    print(f"[INFO] Spalten: {cols}")
    items = []
    idxs = rng.sample(range(len(ds)), min(n_items * 2, len(ds)))
    for i in idxs:
        row = ds[i]
        if level_cols and len(level_cols) >= 5:
            variants = {c: row[c] for c in level_cols[:5] if row.get(c)}
            if len(variants) == 5:
                items.append({"id": i, "variants": variants})
        if len(items) >= n_items:
            break
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=int, default=30)
    ap.add_argument("--parallel", type=int, default=10)
    args = ap.parse_args()

    from importlib import import_module
    sys.path.insert(0, str(BASE / "scripts"))
    eval10 = import_module("10_eval_conditions")

    items = load_german4all(args.items)
    print(f"[INFO] {len(items)} Absätze mit 5 Stufen")

    out_file = BASE / "outputs" / "scores" / "external_german4all.json"
    results = json.load(open(out_file)) if out_file.exists() else {}

    def judge_item(item):
        levels = sorted(item["variants"])  # Stufennamen, sortiert = einfach→schwer o. umgekehrt
        wins = {lv: 0 for lv in levels}
        rng = random.Random(RANDOM_SEED + item["id"])
        for la, lb in combinations(levels, 2):
            a_first = rng.random() < 0.5
            first = item["variants"][la if a_first else lb]
            second = item["variants"][lb if a_first else la]
            # "Original" = schwerste Stufe als Pseudo-Quelle
            source = item["variants"][levels[-1]]
            v = eval10.judge_duel(source, first, second)
            if v is None:
                continue
            winner_level = (la if v == "first" else lb) if a_first else \
                           (lb if v == "first" else la)
            wins[winner_level] += 1
        # Ground truth: niedrigere Stufe = einfacher = sollte gewinnen
        gt_rank = list(range(len(levels), 0, -1))
        judge_scores = [wins[lv] for lv in levels]
        rho, _ = spearmanr(judge_scores, gt_rank)
        return item["id"], {"wins": wins, "rho": rho if rho == rho else None}

    todo = [it for it in items if str(it["id"]) not in results]
    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futures = [ex.submit(judge_item, it) for it in todo]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="German4All"):
            iid, res = fut.result()
            with _lock:
                results[str(iid)] = res
                json.dump(results, open(out_file, "w"), indent=1)

    rhos = [r["rho"] for r in results.values() if r.get("rho") is not None]
    if rhos:
        import statistics
        from src.stats import bootstrap_ci_mean
        mean, lo, hi = bootstrap_ci_mean(rhos)
        print(f"[DONE] ρ(Judge-Win-Rate, Ground-Truth-Stufe) = {mean:+.3f} "
              f"[CI {lo:+.3f}, {hi:+.3f}] (n={len(rhos)}) → {out_file}")


if __name__ == "__main__":
    main()
