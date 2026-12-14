#!/usr/bin/env python
"""Script 24: Item-Auswahl für die Human-Eval-Szenarien A und B.

Das ursprüngliche human_30-Split enthielt 17/30 Paare, in denen der Hybrid-
Loop gar nicht revidiert hatte (Variante 1 == Variante 2) — für den
Loop-Claim informationslos. Dieses Skript zieht stattdessen:

  - 30 Items aus der Schnittmenge der für BEIDE Studien informativen Items
    (zero-shot != hybrid UND generic-rewrite != hybrid; n=52),
    stratifiziert nach Quelltext-Komplexität (Terzile), Seed 42.
    => identische Item-Menge in Studie A und B.
  - je 4 Kontroll-Items pro Studie aus dem jeweiligen "identisch"-Pool
    (bewusst identische Paare; ein aufmerksamer Rater muss dort
    "Unentschieden" wählen — Tie-Kalibrierung analog zur Judge-Kontrolle
    auf identischen Texten).

Output: outputs/human_eval/human_items_A.json / human_items_B.json
(geordnete Item-Listen, Kontrollen per Seed eingestreut; welche Items
Kontrollen sind, steht NUR in human_items_controls_GEHEIM.json).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

BASE = Path(__file__).parent.parent
OUT = BASE / "outputs" / "human_eval"
SEED = 42
N_MAIN = 30
N_CONTROLS = 4


def main() -> None:
    zs = json.load(open(BASE / "outputs/refine/loop_eval_zero-shot_mistral.json"))
    hy = json.load(open(BASE / "outputs/refine/loop_eval_hybrid_mistral.json"))
    gr = json.load(open(BASE / "outputs/refine/loop_eval_generic-rewrite_mistral.json"))
    eval_ids = [str(i) for i in json.load(open(BASE / "data/splits.json"))["eval_100"]]
    cx = {str(t["id"]): t["complexity"]
          for t in json.load(open(BASE / "easylanguage-ai/texte_complexity_top500.json"))}

    diff_a = {i for i in eval_ids if zs[i]["final"].strip() != hy[i]["final"].strip()}
    diff_b = {i for i in eval_ids if gr[i]["final"].strip() != hy[i]["final"].strip()}
    both = sorted(diff_a & diff_b)
    same_a = sorted(set(eval_ids) - diff_a)          # zero-shot == hybrid
    same_b = sorted(set(eval_ids) - diff_b)          # rewrite == hybrid
    print(f"[INFO] informativ A={len(diff_a)}, B={len(diff_b)}, "
          f"Schnittmenge={len(both)}, identisch A={len(same_a)}, B={len(same_b)}")

    # Stratifizierte Ziehung: Komplexitäts-Terzile der Schnittmenge,
    # gleichmäßig 10 pro Terzil.
    rng = random.Random(SEED)
    ranked = sorted(both, key=lambda i: cx.get(i, 0.0))
    # ranked in 3 zusammenhängende Komplexitätsbänder schneiden:
    k = len(ranked) // 3
    bands = [ranked[:k], ranked[k:2 * k], ranked[2 * k:]]
    main_items = []
    for band in bands:
        take = min(N_MAIN // 3, len(band))
        main_items += rng.sample(band, take)
    # Auffüllen, falls Rundung Items schuldig blieb
    rest = [i for i in both if i not in main_items]
    while len(main_items) < N_MAIN and rest:
        main_items.append(rest.pop(rng.randrange(len(rest))))

    ctrl_a = rng.sample(same_a, min(N_CONTROLS, len(same_a)))
    ctrl_b = rng.sample(same_b, min(N_CONTROLS, len(same_b)))

    def interleave(items: list[str], ctrl: list[str], seed_offset: int) -> list[str]:
        r = random.Random(SEED + seed_offset)
        out = list(items) + list(ctrl)
        r.shuffle(out)
        return out

    list_a = interleave(main_items, ctrl_a, 1)
    list_b = interleave(main_items, ctrl_b, 2)

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(list_a, open(OUT / "human_items_A.json", "w"), indent=1)
    json.dump(list_b, open(OUT / "human_items_B.json", "w"), indent=1)
    json.dump({"main": sorted(main_items), "controls_A": sorted(ctrl_a),
               "controls_B": sorted(ctrl_b), "seed": SEED},
              open(OUT / "human_items_controls_GEHEIM.json", "w"), indent=1)

    mc = [cx.get(i, 0) for i in main_items]
    print(f"[OK] {len(main_items)} Hauptitems (Komplexität "
          f"{min(mc):.2f}–{max(mc):.2f}, Ø {sum(mc)/len(mc):.2f}) "
          f"+ {len(ctrl_a)}/{len(ctrl_b)} Kontrollen (A/B)")
    print(f"     → {OUT}/human_items_A.json, human_items_B.json")
    print("     Kontroll-Zuordnung NUR in human_items_controls_GEHEIM.json")


if __name__ == "__main__":
    main()
