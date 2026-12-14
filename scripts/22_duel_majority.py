#!/usr/bin/env python
"""Script 22: Mehrheitsvotum ueber wiederholte Judge-Duelle.

Hintergrund: GPT-OSS-120B via IONOS ist trotz temperature=0 nicht
deterministisch — bei identischen Inputs flippen ~21/100 Einzelurteile
(gemessen 2026-07-14). Einzeldurchlauf-Duelle tragen damit ±7–9 Punkte
Rauschen, das die Bootstrap-CIs (nur Item-Resampling) nicht abbilden.
Knappe Duelle (Paritaets-Claims) sind so nicht interpretierbar.

Dieses Skript gruppiert alle Duell-Dateien in outputs/refine, deren Namen
sich nur um ein "-repN"-Suffix im Aktor-Tag unterscheiden, und berechnet
pro Item das Mehrheitsvotum ueber alle vorhandenen Wiederholungen. Items
ohne Mehrheit (nur bei gerader Rep-Zahl moeglich) zaehlen als Tie.

  poetry run python scripts/22_duel_majority.py
  poetry run python scripts/22_duel_majority.py --min-reps 3
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

BASE = Path(__file__).parent.parent
REFINE = BASE / "outputs" / "refine"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-reps", type=int, default=2,
                    help="Gruppen mit weniger Wiederholungen nicht berichten")
    ap.add_argument("--glob", default="duel_eval_*.json")
    args = ap.parse_args()

    from src.stats import bootstrap_ci_winrate

    groups: dict[str, list[Path]] = defaultdict(list)
    for f in sorted(REFINE.glob(args.glob)):
        base = re.sub(r"-rep\d+(?=\.json$)", "", f.name)
        groups[base].append(f)

    rows = []
    for base, files in sorted(groups.items()):
        if len(files) < args.min_reps:
            continue
        reps = [json.load(open(f)) for f in files]
        common = set(reps[0])
        for r in reps[1:]:
            common &= set(r)
        wins_a = wins_b = ties = 0
        flips = 0
        for k in sorted(common):
            votes = Counter(r[k]["winner"] for r in reps)
            top, n = votes.most_common(1)[0]
            if len(votes) > 1:
                flips += 1
            if n * 2 > sum(votes.values()):
                if top == "a":
                    wins_a += 1
                elif top == "b":
                    wins_b += 1
                else:
                    ties += 1
            else:
                ties += 1
        decided = wins_a + wins_b
        rate, lo, hi = bootstrap_ci_winrate(wins_b, decided) if decided else (0, 0, 0)
        m = re.match(r"duel_eval_(.+)_vs_(.+)_([^_]+)\.json", base)
        a, b = (m.group(1), m.group(2)) if m else ("a", "b")
        rows.append({
            "duel": f"{b} vs. {a}", "reps": len(files), "n": len(common),
            "b_wins": wins_b, "decided": decided, "ties": ties,
            "instabil": flips, "winrate": rate, "ci": (lo, hi),
        })

    w = max((len(r["duel"]) for r in rows), default=20)
    print(f"{'Duell (B vs. A, Winrate = B)':{w}s} {'Reps':>4s} {'n':>4s} "
          f"{'B-Siege':>7s} {'Ties':>4s} {'instabil':>8s} {'Mehrheit':>18s}")
    print("-" * (w + 52))
    for r in rows:
        ci = f"{r['winrate']*100:.0f}% [{r['ci'][0]*100:.0f}-{r['ci'][1]*100:.0f}]"
        print(f"{r['duel']:{w}s} {r['reps']:>4d} {r['n']:>4d} "
              f"{r['b_wins']:>3d}/{r['decided']:<3d} {r['ties']:>4d} "
              f"{r['instabil']:>8d} {ci:>18s}")

    out = REFINE.parent / "report" / "duel_majority.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(out, "w"), ensure_ascii=False, indent=1, default=list)
    print(f"\n[DONE] → {out}")


if __name__ == "__main__":
    main()
