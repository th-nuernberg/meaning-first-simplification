#!/usr/bin/env python
"""Exportiert das HUMAN-30-Paket für die menschliche Blindbewertung.

Erzeugt pro Item: Quelltext + Output zweier Bedingungen (anonymisiert als
Variante 1/2, Reihenfolge randomisiert mit festem Seed) als JSON und CSV —
Grundlage für ein neues Szenario auf der the app-Annotationsplattform.

Voraussetzung: beide Loop-Dateien für den EVAL-Split existieren
(scripts/09_critic_loop.py --split eval --condition zero-shot|hybrid).
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

BASE = Path(__file__).parent.parent
RANDOM_SEED = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="zero-shot")
    ap.add_argument("--b", default="hybrid")
    ap.add_argument("--actor", default="mistral")
    ap.add_argument("--item-ids", default=None,
                    help="JSON-Datei mit geordneter Item-ID-Liste "
                         "(z.B. aus Script 24); default: splits.human_30")
    args = ap.parse_args()

    if args.item_ids:
        human30 = [str(i) for i in json.load(open(args.item_ids))]
    else:
        splits = json.load(open(BASE / "data" / "splits.json"))
        human30 = [str(i) for i in splits["human_30"]]

    def load(cond):
        f = BASE / "outputs" / "refine" / f"loop_eval_{cond}_{args.actor}.json"
        if not f.exists():
            sys.exit(f"[FEHLER] {f} fehlt — erst scripts/09_critic_loop.py "
                     f"--split eval --condition {cond} laufen lassen.")
        return json.load(open(f))

    res_a, res_b = load(args.a), load(args.b)
    texts = {str(t["id"]): t["content"]
             for t in json.load(open(BASE / "easylanguage-ai" / "texte_complexity_top500.json"))}

    rows, key = [], []
    for item_id in human30:
        if item_id not in res_a or item_id not in res_b:
            print(f"[WARN] Item {item_id} unvollständig — übersprungen")
            continue
        rng = random.Random(RANDOM_SEED + int(item_id))
        a_first = rng.random() < 0.5
        v1 = res_a[item_id]["final"] if a_first else res_b[item_id]["final"]
        v2 = res_b[item_id]["final"] if a_first else res_a[item_id]["final"]
        rows.append({"item_id": item_id, "source": texts[item_id],
                     "variante_1": v1, "variante_2": v2})
        key.append({"item_id": item_id,
                    "variante_1": args.a if a_first else args.b,
                    "variante_2": args.b if a_first else args.a})

    out_dir = BASE / "outputs" / "human_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Bedingungen im Dateinamen, damit mehrere Vergleichspaare koexistieren
    # (z.B. zero-shot_vs_hybrid und generic-rewrite_vs_hybrid).
    tag = f"{args.a}_vs_{args.b}"
    json.dump(rows, open(out_dir / f"human30_{tag}_blind.json", "w"),
              ensure_ascii=False, indent=1)
    json.dump(key, open(out_dir / f"human30_{tag}_KEY_GEHEIM.json", "w"), indent=1)
    with open(out_dir / f"human30_{tag}_blind.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "source", "variante_1", "variante_2"])
        w.writeheader()
        w.writerows(rows)
    print(f"[OK] {len(rows)} Items → {out_dir}/human30_{tag}_blind.{{json,csv}}")
    print("[HINWEIS] KEY-Datei NICHT an Rater geben.")


if __name__ == "__main__":
    main()
