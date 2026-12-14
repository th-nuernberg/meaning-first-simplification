#!/usr/bin/env python
"""Script 25: Auswertung der LLARS-Humanstudien (Szenarien 819/820/824).

Liest den Ergebnis-Export der LLARS-v1-API (GET /scenarios/<id>/results,
Format wie outputs/human_eval/scenario-824-results.json) und die zugehoerige
Schluesseldatei (human30_*_KEY_GEHEIM.json; Paar NN = Key-Index NN-1,
variante_1 = Praesentations-Slot A) und berichtet:

  - Winrate ueber die 30 Hauptitems mit exaktem Binomial-CI und -Test,
  - Kontrollpaare (identische Texte) separat als Positions-Default-Sonde,
  - per-Rater-Aufschluesselung,
  - Cohen's kappa der beiden Rater mit der groessten Ueberlappung,
  - Positions-Robustheit (Winrate der Referenzbedingung je Slot).

Referenzlauf (Studie C, Szenario 824) reproduziert die manuell verifizierten
Zahlen aus outputs/human_eval/rater_notes.md: 44/60 = 73,3 % fuer
zero-shot-medium, CI [60, 84], p = 0,0004, kappa = -0,19, Kontrollen 4/4 "A".

  poetry run python scripts/25_human_eval_analysis.py --scenario 824
  poetry run python scripts/25_human_eval_analysis.py --scenario 819 --fetch
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

BASE = Path(__file__).parent.parent
API = os.environ.get("LLARS_BASE_URL",
                     "https://rating-platform.example.org/api/v1")

# Szenario -> (Schluesseldatei, Referenzbedingung fuer die Winrate)
STUDIES = {
    819: ("human30_zero-shot_vs_hybrid_KEY_GEHEIM.json", "zero-shot"),
    820: ("human30_generic-rewrite_vs_hybrid_KEY_GEHEIM.json",
          "generic-rewrite"),
    824: ("human30_hybrid_vs_zero-shot-medium_KEY_GEHEIM.json",
          "zero-shot-medium"),
}


def fetch_export(scenario: int) -> dict:
    import requests
    from dotenv import load_dotenv
    load_dotenv(BASE / ".env")
    api_key = os.environ.get("LLARS_API_KEY")
    if not api_key:
        sys.exit("[FEHLER] LLARS_API_KEY nicht gesetzt.")
    r = requests.get(f"{API}/scenarios/{scenario}/results",
                     headers={"X-API-Key": api_key}, timeout=60)
    r.raise_for_status()
    out = BASE / "outputs" / "human_eval" / f"scenario-{scenario}-results.json"
    out.write_text(json.dumps(r.json(), ensure_ascii=False, indent=1))
    print(f"[INFO] Export -> {out}")
    return r.json()


def pair_no(label: str) -> int | None:
    digits = "".join(ch for ch in label if ch.isdigit())
    return int(digits) if digits else None


def binom_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    from scipy.stats import beta
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def cohens_kappa(pairs: list[tuple[str, str]]) -> float | None:
    if len(pairs) < 2:
        return None
    cats = sorted({x for p in pairs for x in p})
    if len(cats) < 2:
        return 1.0
    n = len(pairs)
    po = sum(1 for a, b in pairs if a == b) / n
    pe = sum((sum(1 for a, _ in pairs if a == c) / n)
             * (sum(1 for _, b in pairs if b == c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", type=int, required=True,
                    choices=sorted(STUDIES))
    ap.add_argument("--fetch", action="store_true",
                    help="Export frisch von der LLARS-API holen")
    ap.add_argument("--export", default=None,
                    help="Pfad zu einem vorhandenen Export-JSON")
    args = ap.parse_args()

    key_file, ref_cond = STUDIES[args.scenario]
    key = json.load(open(BASE / "outputs" / "human_eval" / key_file))

    if args.fetch:
        data = fetch_export(args.scenario)
    else:
        path = (BASE / args.export if args.export else
                BASE / "outputs" / "human_eval" /
                f"scenario-{args.scenario}-results.json")
        if not path.exists():
            sys.exit(f"[FEHLER] Kein Export unter {path} — mit --fetch holen.")
        data = json.load(open(path))

    votes = []
    for r in data.get("rows", []):
        v = (r.get("vote_value_str") or "").strip().upper()
        no = pair_no(r.get("item_label") or "")
        if v not in ("A", "B", "TIE") or no is None or not 1 <= no <= len(key):
            continue
        k = key[no - 1]
        votes.append(dict(
            pair=no, rater=r.get("voter_username") or str(r.get("voter_id")),
            vote=v, control=bool(k.get("control")), item_id=k["item_id"],
            winner=None if v == "TIE" else
            (k["variante_1"] if v == "A" else k["variante_2"]),
            ref_slot="A" if k["variante_1"] == ref_cond else "B",
            time_ms=r.get("time_on_item_ms")))

    main_votes = [v for v in votes if not v["control"]]
    ctrl_votes = [v for v in votes if v["control"]]

    print(f"Szenario {args.scenario} ({key_file[:-len('_KEY_GEHEIM.json')]}): "
          f"{len(votes)} Votes gesamt, {len(main_votes)} auf Hauptitems, "
          f"{len(ctrl_votes)} auf Kontrollen")
    per_rater = collections.Counter(v["rater"] for v in votes)
    print(f"Rater: {dict(per_rater)}")
    ties = sum(1 for v in votes if v["vote"] == "TIE")
    print(f"Tie-Votes: {ties}")

    if not main_votes:
        print("[HINWEIS] Noch keine Hauptitem-Votes — nichts auszuwerten.")
        return

    from scipy.stats import binomtest
    wins = sum(1 for v in main_votes if v["winner"] == ref_cond)
    dec = [v for v in main_votes if v["winner"] is not None]
    lo, hi = binom_ci(wins, len(dec))
    p = binomtest(wins, len(dec)).pvalue
    print(f"\nHauptergebnis: {ref_cond} gewinnt {wins}/{len(dec)} "
          f"({wins/len(dec):.1%}), exaktes 95%-CI [{lo:.1%}, {hi:.1%}], "
          f"Binomial-p={p:.4g}")

    for rater in per_rater:
        rv = [v for v in main_votes if v["rater"] == rater and v["winner"]]
        rw = sum(1 for v in rv if v["winner"] == ref_cond)
        if rv:
            print(f"  {rater}: {rw}:{len(rv)-rw} fuer {ref_cond}")

    for slot in ("A", "B"):
        sv = [v for v in main_votes if v["ref_slot"] == slot and v["winner"]]
        if sv:
            sw = sum(1 for v in sv if v["winner"] == ref_cond)
            print(f"  Positions-Robustheit ({ref_cond} in Slot {slot}): "
                  f"{sw}/{len(sv)} ({sw/len(sv):.1%})")

    # kappa ueber die gewaehlte BEDINGUNG (nicht den A/B-Slot): beide Rater
    # sehen dieselbe Slot-Zuordnung, die Marginals unterscheiden sich aber —
    # so wurde auch die manuelle 824-Auswertung gerechnet (kappa = -0,19).
    by_pair: dict[int, dict[str, str]] = collections.defaultdict(dict)
    for v in main_votes:
        if v["winner"] is not None:
            by_pair[v["pair"]][v["rater"]] = v["winner"]
    top2 = [r for r, _ in per_rater.most_common(2)]
    shared = [(d[top2[0]], d[top2[1]]) for d in by_pair.values()
              if len(top2) == 2 and top2[0] in d and top2[1] in d]
    if shared:
        agree = sum(1 for a, b in shared if a == b)
        kappa = cohens_kappa(shared)
        print(f"\nItem-Ebene ({top2[0]} vs. {top2[1]}, {len(shared)} "
              f"gemeinsame Paare): {agree}/{len(shared)} einig, "
              f"Cohen's kappa={kappa:+.2f}" if kappa is not None else "")

    if ctrl_votes:
        cc = collections.Counter(v["vote"] for v in ctrl_votes)
        print(f"\nKontrollpaare (identische Texte): {len(ctrl_votes)} Votes, "
              f"Verteilung {dict(cc)} — erwartet: Tie bzw. bei Zwangswahl "
              f"Positions-Default")

    out = BASE / "outputs" / "human_eval" / \
        f"analysis_{args.scenario}.json"
    json.dump(dict(scenario=args.scenario, ref_condition=ref_cond,
                   n_votes=len(votes), n_main=len(main_votes),
                   n_control=len(ctrl_votes), n_tie=ties,
                   wins_ref=wins, n_decided=len(dec),
                   ci=[lo, hi], p_binomial=p,
                   per_rater=dict(per_rater)),
              open(out, "w"), ensure_ascii=False, indent=1)
    print(f"\n[DONE] -> {out}")


if __name__ == "__main__":
    main()
