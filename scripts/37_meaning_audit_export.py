#!/usr/bin/env python
"""Script 37: Human-Audit der Meaning-Stage (Reviewer-Q3).

Baut eine stratifizierte Stichprobe von Kernbotschafts-Verdikten aus dem
zentralen Cross-Style-Vergleich (EVAL-100: Loop-hybrid vs.
Zero-Shot-Medium-flat) und exportiert sie blind zur menschlichen Annotation.

Da die Duell-Dateien nur Zaehlwerte speichern, werden die per-Botschaft-
Verdikte hier frisch berechnet (Extraktion aus dem Cache, Confirmer neu,
Temperatur 0) und als Schluessel eingefroren — ein Audit des Instruments,
nicht eines historischen Laufs; Endpoint-Nichtdeterminismus ist als
Run-to-Run-Rauschen bekannt (21/100 Duell-Flips) und wird im Agreement-
Bericht mitdiskutiert.

Strata: alle "fehlt"- und "abgeschwaecht"-Verdikte beider Bedingungen plus
eine Zufallsauswahl "enthalten" bis zur Zielgroesse (Default 200), Seed 42.
Sicherheitsrelevante Items (Safety-Labels, Script 20) werden im Schluessel
markiert.

Export:
  outputs/human_eval/meaning_audit_blind.csv   (unit_id, Quelle, Kandidat,
                                                Kernbotschaft, leere Spalte
                                                "urteil" fuer die Annotation:
                                                enthalten/abgeschwaecht/fehlt)
  outputs/human_eval/meaning_audit_KEY_GEHEIM.json

Analyse (nach der Annotation, eine CSV je Annotator:in mit gefuellter
"urteil"-Spalte):
  poetry run python scripts/37_meaning_audit_export.py --analyze a1.csv a2.csv

  poetry run python scripts/37_meaning_audit_export.py            # Export
  poetry run python scripts/37_meaning_audit_export.py --target 150
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
BASE = Path(__file__).parent.parent

CONDITIONS = {
    "cond1": ("outputs/refine/loop_eval_hybrid_mistral.json", "hybrid"),
    "cond2": ("outputs/refine/loop_eval_zero-shot_medium-flat.json",
              "zero-shot-medium-flat"),
}
BLIND_CSV = BASE / "outputs" / "human_eval" / "meaning_audit_blind.csv"
KEY_FILE = BASE / "outputs" / "human_eval" / "meaning_audit_KEY_GEHEIM.json"
VERDICT_MAP = {"enthalten": "enthalten", "abgeschwaecht": "abgeschwaecht",
               "abgeschwächt": "abgeschwaecht", "fehlt": "fehlt"}


def load_safety_ids() -> set[str]:
    """Items mit >=1 sicherheitsrelevanter Proposition (Script 20)."""
    p = BASE / "outputs" / "safety" / "safety_labels.json"
    if not p.exists():
        return set()
    data = json.load(open(p))
    return {iid for iid, v in data.items()
            if isinstance(v, dict) and v.get("propositions")}


def collect_verdicts(parallel: int) -> list[dict]:
    from src.critics import coverage_critic
    texts = {str(t["id"]): t["content"] for t in
             json.load(open(BASE / "easylanguage-ai" /
                            "texte_complexity_top500.json"))}
    gens = {c: json.load(open(BASE / f)) for c, (f, _) in CONDITIONS.items()}
    items = sorted(set(gens["cond1"]) & set(gens["cond2"]) & set(texts))

    units, lock = [], threading.Lock()

    def work(i, cond):
        res = coverage_critic.critique(texts[i], gens[cond][i]["final"])
        return i, cond, res["checks"]

    jobs = [(i, c) for i in items for c in CONDITIONS]
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = [ex.submit(work, i, c) for i, c in jobs]
        for n, fut in enumerate(as_completed(futs), 1):
            i, cond, checks = fut.result()
            with lock:
                for pos, c in enumerate(checks):
                    units.append(dict(
                        item_id=i, condition=CONDITIONS[cond][1],
                        message_pos=pos, message=c["message"],
                        verdict=VERDICT_MAP.get(c["verdict"], c["verdict"]),
                        nli_entailment=c.get("entailment"),
                        source=texts[i], candidate=gens[cond][i]["final"]))
            if n % 20 == 0:
                print(f"  [{n}/{len(jobs)}] Kandidaten geprueft", flush=True)
    return units


def export(target: int, parallel: int):
    from src.critics import coverage_critic  # noqa: F401 — Warm-up
    coverage_critic  # (Import vor dem Threading, vgl. 09_critic_loop)
    units = collect_verdicts(parallel)
    rng = random.Random(42)

    non_contained = [u for u in units if u["verdict"] != "enthalten"]
    contained = [u for u in units if u["verdict"] == "enthalten"]
    n_fill = max(0, target - len(non_contained))
    sample = non_contained + rng.sample(contained,
                                        min(n_fill, len(contained)))
    rng.shuffle(sample)

    safety = load_safety_ids()
    key_rows = []
    with open(BLIND_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["unit_id", "quelle", "vereinfachung", "kernbotschaft",
                    "urteil (enthalten/abgeschwaecht/fehlt)"])
        for n, u in enumerate(sample, 1):
            uid = f"U{n:03d}"
            w.writerow([uid, u["source"], u["candidate"], u["message"], ""])
            key_rows.append(dict(unit_id=uid, item_id=u["item_id"],
                                 condition=u["condition"],
                                 message_pos=u["message_pos"],
                                 instrument_verdict=u["verdict"],
                                 nli_entailment=u["nli_entailment"],
                                 safety_item=u["item_id"] in safety))
    json.dump(key_rows, open(KEY_FILE, "w"), ensure_ascii=False, indent=1)

    from collections import Counter
    strata = Counter(r["instrument_verdict"] for r in key_rows)
    print(f"\n[DONE] {len(key_rows)} Einheiten -> {BLIND_CSV.name}")
    print(f"Strata: {dict(strata)}; Safety-Items: "
          f"{sum(1 for r in key_rows if r['safety_item'])}")
    print(f"Schluessel (NICHT an Annotator:innen geben): {KEY_FILE.name}")
    print(f"Verdikt-Grundgesamtheit: {Counter(u['verdict'] for u in units)}")


def analyze(files: list[str]):
    key = {r["unit_id"]: r for r in json.load(open(KEY_FILE))}
    raters = {}
    for path in files:
        with open(BASE / path if not Path(path).is_absolute() else path) as f:
            rows = list(csv.DictReader(f))
        col = [c for c in rows[0] if c.startswith("urteil")][0]
        raters[Path(path).stem] = {
            r["unit_id"]: VERDICT_MAP.get(r[col].strip().lower())
            for r in rows if r[col].strip()}

    from collections import Counter
    for name, votes in raters.items():
        both = [(votes[u], key[u]["instrument_verdict"])
                for u in votes if u in key and votes[u]]
        agree = sum(1 for a, b in both if a == b)
        conf = Counter(both)
        print(f"\n{name}: {len(both)} Urteile, Uebereinstimmung mit "
              f"Instrument {agree}/{len(both)} ({agree/len(both):.1%})")
        print("  Konfusion (Mensch, Instrument):", dict(conf))
    if len(raters) >= 2:
        (n1, v1), (n2, v2) = list(raters.items())[:2]
        shared = [u for u in v1 if u in v2 and v1[u] and v2[u]]
        agree = sum(1 for u in shared if v1[u] == v2[u])
        print(f"\nInter-Annotator ({n1} vs. {n2}): {agree}/{len(shared)} "
              f"({agree/len(shared):.1%} bei {len(shared)} gemeinsamen)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=200)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--analyze", nargs="*", default=None,
                    help="annotierte CSVs auswerten statt exportieren")
    args = ap.parse_args()
    if args.analyze:
        analyze(args.analyze)
    else:
        export(args.target, args.parallel)


if __name__ == "__main__":
    main()
