#!/usr/bin/env python
"""Script 38: Human-Eval-Szenario D — Ministral-3B-Student vs. Medium-Teacher.

Arbitriert den Destillations-Headline-Claim human (Meaning-Paritaet,
TOST +/-5pp; Aggregat 65:35 fuer den Teacher, Simplizitaets-Stufe):
bislang existiert dafuer keine menschliche Bestaetigung (Reviewer-Q4).

Design exakt wie Studie C (Script 28):
  - GLEICHE 30 Hauptitems (human_items_controls_GEHEIM.json) — Vergleich
    Mensch vs. Form-Judge vs. Judge-v2 auf identischen Items, jetzt auch
    fuer das Studenten-Duell.
  - Student: loop_eval_student-dpo-medium_ministral3-3b.json (der im Paper
    berichtete dpo-medium-Checkpoint); Teacher: Medium-flat.
  - 4 Kontrollpaare als medium-vs-medium (identisch), aus Nicht-Hauptitems
    (Seed 42+5); Item-Reihenfolge Seed 42+6; Slot-Randomisierung pro Item
    wie gehabt (Seed 42+item_id).

  poetry run python scripts/38_create_human_eval_d.py --dry-run
  LLARS_API_KEY=... poetry run python scripts/38_create_human_eval_d.py
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

BASE = Path(__file__).parent.parent
HUMAN_DIR = BASE / "outputs" / "human_eval"
API = os.environ.get("LLARS_BASE_URL",
                     "https://rating-platform.example.org/api/v1")
SEED = 42
TAG = "student-ministral_vs_zero-shot-medium"

sys.path.insert(0, str(BASE / "scripts"))
_c23 = importlib.import_module("23_create_llars_human_eval")

SPEC = {
    "tag": TAG,
    "name": "Sprachvereinfachung — Studie D (34 Paare)",
    "slug": "app-humaneval-d",
    "description": (
        "Blinder Paarvergleich, 30 informative Items aus EVAL-100 (gleiche "
        "Hauptitems wie Studie A/B/C) plus 4 identische Kontrollpaare. "
        "Bedingungen (für Rater unsichtbar): destillierter 3B-Student "
        "(Ministral, dpo-medium) vs. zero-shot-medium (layout-normalisiert); "
        "Reihenfolge pro Item seed-randomisiert (Seed 42)."
    ),
}


def build_blind_and_key() -> None:
    geheim = json.load(open(HUMAN_DIR / "human_items_controls_GEHEIM.json"))
    main_items = [str(i) for i in geheim["main"]]
    stu = json.load(open(
        BASE / "outputs/refine/loop_eval_student-dpo-medium_ministral3-3b.json"))
    med = json.load(open(
        BASE / "outputs/refine/loop_eval_zero-shot_medium-flat.json"))
    texts = {str(t["id"]): t["content"] for t in
             json.load(open(BASE / "easylanguage-ai/"
                            "texte_complexity_top500.json"))}

    rng = random.Random(SEED + 5)
    pool = sorted(set(stu) & set(med) & set(texts) - set(main_items))
    controls = rng.sample(pool, 4)

    ordered = list(main_items) + controls
    random.Random(SEED + 6).shuffle(ordered)

    rows, key = [], []
    for iid in ordered:
        r = random.Random(SEED + int(iid))
        if iid in controls:
            v1 = v2 = med[iid]["final"]
            c1 = c2 = "zero-shot-medium"
        else:
            a_first = r.random() < 0.5
            v1 = stu[iid]["final"] if a_first else med[iid]["final"]
            v2 = med[iid]["final"] if a_first else stu[iid]["final"]
            c1 = "student-ministral" if a_first else "zero-shot-medium"
            c2 = "zero-shot-medium" if a_first else "student-ministral"
        rows.append({"item_id": iid, "source": texts[iid],
                     "variante_1": v1, "variante_2": v2})
        key.append({"item_id": iid, "variante_1": c1, "variante_2": c2,
                    "control": iid in controls})

    json.dump(rows, open(HUMAN_DIR / f"human30_{TAG}_blind.json", "w"),
              ensure_ascii=False, indent=1)
    json.dump(key, open(HUMAN_DIR / f"human30_{TAG}_KEY_GEHEIM.json", "w"),
              indent=1)
    geheim["controls_D"] = sorted(controls)
    json.dump(geheim, open(HUMAN_DIR / "human_items_controls_GEHEIM.json",
                           "w"), indent=1)
    print(f"[OK] {len(rows)} Paare (30 Haupt + 4 Kontrollen) "
          f"→ human30_{TAG}_blind.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    build_blind_and_key()
    payload = _c23.build_payload(SPEC)
    out = HUMAN_DIR / f"llars_payload_{TAG}.json"
    json.dump(payload, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"[BUILD] {SPEC['name']}: {len(payload['items']['items'])} Items "
          f"→ {out}")

    if args.dry_run:
        print("[DRY-RUN] Nichts gesendet.")
        return

    api_key = os.environ.get("LLARS_API_KEY") or os.environ.get("LLARS_API")
    if not api_key:
        sys.exit("[FEHLER] LLARS_API_KEY nicht gesetzt.")
    s = requests.Session()
    s.headers["X-API-Key"] = api_key
    r = s.post(f"{API}/scenarios", json=payload, timeout=60)
    if r.status_code != 201:
        sys.exit(f"[FEHLER] HTTP {r.status_code}\n{r.text[:500]}")
    sc = r.json()["scenario"]
    print(f"[OK] Szenario-ID {sc.get('id')}, Items {sc.get('items_imported')}")
    print(f"     Rater-Link: https://rating-platform.example.org/join/"
          f"{SPEC['slug']}")


if __name__ == "__main__":
    main()
