#!/usr/bin/env python
"""Script 28: Human-Eval-Szenario C — hybrid vs. Medium-Zero-Shot (blind).

Arbitriert den Judge-Blindfleck-Befund (16.07.): Der Form-Judge kuert hybrid
gegen Medium 3/3 auch dort, wo Handlesung Medium inhaltlich klar vorn sieht;
Judge-v2 (Inhalt vor Form) dreht das Bild. Menschen entscheiden.

Design (analog Szenarien A/B, Script 23/24, mit zwei Abweichungen):
  - GLEICHE 30 Hauptitems wie A/B (human_items_controls_GEHEIM.json) —
    dreifacher Vergleich Mensch vs. Form-Judge vs. Judge-v2 auf identischen
    Items.
  - Medium in der FLAT-Fassung (Zeilen-Layout wuerde die Bedingung ueber
    Items hinweg entblinden; Layout-Effekt ist separat gemessen: +10 pp).
  - 4 Kontrollpaare als hybrid-vs-hybrid (identisch): zwischen zwei
    Modellen existieren keine natuerlich identischen Paare. Zuordnung nur
    in der GEHEIM-Datei.

  LLARS_API_KEY=... poetry run python scripts/28_create_human_eval_c.py --dry-run
  LLARS_API_KEY=... poetry run python scripts/28_create_human_eval_c.py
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
API = os.environ.get("LLARS_BASE_URL", "https://rating-platform.example.org/api/v1")
SEED = 42
TAG = "hybrid_vs_zero-shot-medium"

sys.path.insert(0, str(BASE / "scripts"))
_c23 = importlib.import_module("23_create_llars_human_eval")

SPEC = {
    "tag": TAG,
    "name": "Sprachvereinfachung — Studie C (34 Paare)",
    "slug": "app-humaneval-c",
    "description": (
        "Blinder Paarvergleich, 30 informative Items aus EVAL-100 (gleiche "
        "Hauptitems wie Studie A/B) plus 4 identische Kontrollpaare "
        "(Tie-Kalibrierung). Bedingungen (für Rater unsichtbar): hybrid vs. "
        "zero-shot-medium (layout-normalisiert); Reihenfolge pro Item "
        "seed-randomisiert (Seed 42). Provenienz liegt in Feature.model_id "
        "(generated_by)."
    ),
}


def build_blind_and_key() -> None:
    geheim = json.load(open(HUMAN_DIR / "human_items_controls_GEHEIM.json"))
    main_items = [str(i) for i in geheim["main"]]
    hyb = json.load(open(BASE / "outputs/refine/loop_eval_hybrid_mistral.json"))
    med = json.load(open(BASE / "outputs/refine/loop_eval_zero-shot_medium-flat.json"))
    texts = {str(t["id"]): t["content"] for t in
             json.load(open(BASE / "easylanguage-ai/texte_complexity_top500.json"))}

    # 4 Kontrollen: hybrid zweimal, aus Nicht-Hauptitems gezogen (Seed 42+3)
    rng = random.Random(SEED + 3)
    pool = sorted(set(hyb) & set(med) & set(texts) - set(main_items))
    controls = rng.sample(pool, 4)

    ordered = list(main_items) + controls
    random.Random(SEED + 4).shuffle(ordered)

    rows, key = [], []
    for iid in ordered:
        r = random.Random(SEED + int(iid))
        if iid in controls:
            v1 = v2 = hyb[iid]["final"]
            c1 = c2 = "hybrid"
        else:
            a_first = r.random() < 0.5
            v1 = hyb[iid]["final"] if a_first else med[iid]["final"]
            v2 = med[iid]["final"] if a_first else hyb[iid]["final"]
            c1 = "hybrid" if a_first else "zero-shot-medium"
            c2 = "zero-shot-medium" if a_first else "hybrid"
        rows.append({"item_id": iid, "source": texts[iid],
                     "variante_1": v1, "variante_2": v2})
        key.append({"item_id": iid, "variante_1": c1, "variante_2": c2,
                    "control": iid in controls})

    json.dump(rows, open(HUMAN_DIR / f"human30_{TAG}_blind.json", "w"),
              ensure_ascii=False, indent=1)
    json.dump(key, open(HUMAN_DIR / f"human30_{TAG}_KEY_GEHEIM.json", "w"), indent=1)
    geheim["controls_C"] = sorted(controls)
    json.dump(geheim, open(HUMAN_DIR / "human_items_controls_GEHEIM.json", "w"),
              indent=1)
    print(f"[OK] {len(rows)} Paare (30 Haupt + 4 Kontrollen) → human30_{TAG}_blind.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    build_blind_and_key()
    payload = _c23.build_payload(SPEC)
    out = HUMAN_DIR / f"llars_payload_{TAG}.json"
    json.dump(payload, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"[BUILD] {SPEC['name']}: {len(payload['items']['items'])} Items → {out}")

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
    print(f"     Rater-Link: https://rating-platform.example.org/join/{SPEC['slug']}")


if __name__ == "__main__":
    main()
