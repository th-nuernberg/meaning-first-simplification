#!/usr/bin/env python
"""Script 23: Legt die Human-Eval-Szenarien in LLARS an (v1-API, One-Shot).

Erzeugt zwei blinde Paarvergleichs-Szenarien à 30 Items (gleiche Items,
Reihenfolge pro Item seed-randomisiert durch Script 17):
  A: zero-shot vs. hybrid          — arbitriert den Loop-Effekt (68 % GPT-Judge)
  B: generic-rewrite vs. hybrid    — arbitriert den Rewrite-Paritäts-Befund (42 %)

Designentscheidungen (2026-07-15, im Projektteam abgestimmt):
  - Comparison-Interface, allow_tie=True (Ties sind bei Paritätsclaims das
    Signal — anders als beim LLM-Judge wird hier NICHT forced-choice gefragt).
  - 16-Regeln-Kriterium, Wortlaut identisch zum Judge-Prompt (Study 1:
    kriterienreferenziert, sonst ist Mensch-vs-Judge nicht vergleichbar).
  - show_source=False; die wahre Bedingung wandert über `generated_by` in
    Feature.model_id — Rater bleiben blind, der Export trägt die Provenienz
    von Tag 1 (Lektion aus Szenario 177, dessen Provenienz verloren ging).
  - Szenario-Namen neutral (kein Bedingungs-Hinweis für Rater).
  - Referral-Links zur Selbstregistrierung: /join/<slug>.

Auth: API-Key kommt aus der Umgebungsvariable LLARS_API_KEY — bewusst kein
CLI-Argument, damit der Key nicht in Shell-History/Prozessliste landet.

  LLARS_API_KEY=... poetry run python scripts/23_create_llars_human_eval.py --dry-run
  LLARS_API_KEY=... poetry run python scripts/23_create_llars_human_eval.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()  # .env im Projektverzeichnis (z.B. LLARS_API_KEY=...)

BASE = Path(__file__).parent.parent
HUMAN_DIR = BASE / "outputs" / "human_eval"
API = os.environ.get("LLARS_BASE_URL", "https://rating-platform.example.org/api/v1")

QUESTION_DE = "Welche Vereinfachung hält die 16 Regeln der Einfachen Sprache besser ein?"
QUESTION_EN = "Which simplification better follows the 16 plain-language rules?"

CRITERIA = [
    "Keine Inhalte weglassen",
    "Nichts hinzufügen",
    "Bedeutung erhalten",
]

SCENARIOS = [
    {
        "tag": "zero-shot_vs_hybrid",
        "name": "Sprachvereinfachung — Studie A (34 Paare)",
        "slug": "app-humaneval-a",
        "description": (
            "Blinder Paarvergleich, 30 informative Items aus EVAL-100 plus 4 identische Kontrollpaare (Tie-Kalibrierung). "
            "Bedingungen (für Rater unsichtbar): zero-shot vs. hybrid; "
            "Reihenfolge pro Item seed-randomisiert (Script 17, Seed 42). "
            "Provenienz liegt in Feature.model_id (generated_by)."
        ),
    },
    {
        "tag": "generic-rewrite_vs_hybrid",
        "name": "Sprachvereinfachung — Studie B (34 Paare)",
        "slug": "app-humaneval-b",
        "description": (
            "Blinder Paarvergleich, 30 informative Items aus EVAL-100 plus 4 identische Kontrollpaare (gleiche Hauptitems wie "
            "Studie A). Bedingungen (für Rater unsichtbar): generic-rewrite "
            "vs. hybrid; Reihenfolge pro Item seed-randomisiert (Script 17, "
            "Seed 42). Provenienz liegt in Feature.model_id (generated_by)."
        ),
    },
]


def task_description() -> dict:
    """Briefing für die Rater: Aufgabe + die vollständigen 16 Regeln."""
    rules = (BASE / "prompts" / "simplification_simple.md").read_text().strip()
    de = (
        "## Aufgabe\n\n"
        "Sie sehen einen Original-Beratungstext und zwei Vereinfachungen "
        "(Variante 1 und 2). Entscheiden Sie, **welche Variante die 16 Regeln "
        "der Einfachen Sprache besser einhält**. Beachten Sie dabei auch: "
        "Keine Inhalte weglassen, nichts hinzufügen, Bedeutung erhalten.\n\n"
        "Wenn beide Varianten die Regeln gleich gut (oder gleich schlecht) "
        "einhalten, wählen Sie **Unentschieden** — das ist ein ebenso "
        "wertvolles Urteil wie eine klare Präferenz.\n\n"
        "## Die 16 Regeln\n\n" + rules
    )
    en = (
        "## Task\n\n"
        "You see an original counselling text and two simplifications "
        "(variant 1 and 2). Decide which variant better follows the 16 "
        "German plain-language rules (shown in German below). Also check: "
        "no content omitted, nothing added, meaning preserved. If both are "
        "equal, choose tie.\n\n" + rules
    )
    return {"de": de, "en": en}


def build_payload(spec: dict) -> dict:
    blind = json.load(open(HUMAN_DIR / f"human30_{spec['tag']}_blind.json"))
    key = {k["item_id"]: k for k in
           json.load(open(HUMAN_DIR / f"human30_{spec['tag']}_KEY_GEHEIM.json"))}

    items = []
    for i, row in enumerate(blind, 1):
        iid = row["item_id"]
        k = key[iid]
        items.append({
            "id": iid,
            "label": f"Paar {i:02d}",
            "source": {"type": "human"},
            "content": row["source"],
            "metadata": {"app_source_id": iid, "pair": spec["tag"]},
            "features": [
                {"type": "candidate", "content": row["variante_1"],
                 "generated_by": f"app:{k['variante_1']}"},
                {"type": "candidate", "content": row["variante_2"],
                 "generated_by": f"app:{k['variante_2']}"},
            ],
        })

    return {
        "name": spec["name"],
        "description": spec["description"],
        "eval_config": {
            "type": "comparison",
            "config": {
                "question": {"de": QUESTION_DE, "en": QUESTION_EN},
                "criteria": CRITERIA,
                "allow_tie": True,
                "show_source": False,
                "task_description_markdown": task_description(),
            },
        },
        "items": {"items": items},
        "referral_link": {
            "slug": spec["slug"],
            "label": spec["name"],
            "role_name": "evaluator",
            "campaign_name": "the app Human-Eval 2026-07",
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="Payloads nur bauen und lokal speichern, nichts senden")
    args = ap.parse_args()

    payloads = [(spec, build_payload(spec)) for spec in SCENARIOS]

    for spec, p in payloads:
        n_items = len(p["items"]["items"])
        out = HUMAN_DIR / f"llars_payload_{spec['tag']}.json"
        json.dump(p, open(out, "w"), ensure_ascii=False, indent=1)
        print(f"[BUILD] {spec['name']}: {n_items} Items → {out}")

    if args.dry_run:
        print("[DRY-RUN] Nichts gesendet.")
        return

    api_key = os.environ.get("LLARS_API_KEY") or os.environ.get("LLARS_API")
    if not api_key:
        sys.exit("[FEHLER] LLARS_API_KEY ist nicht gesetzt (weder als Umgebungs-"
                 "variable noch in .env).\n"
                 "  LLARS_API_KEY=... poetry run python scripts/23_create_llars_human_eval.py")

    s = requests.Session()
    s.headers["X-API-Key"] = api_key
    for spec, p in payloads:
        r = s.post(f"{API}/scenarios", json=p, timeout=60)
        if r.status_code != 201:
            print(f"[FEHLER] {spec['name']}: HTTP {r.status_code}\n{r.text[:500]}")
            continue
        sc = r.json()["scenario"]
        print(f"[OK] {spec['name']}")
        print(f"     Szenario-ID : {sc.get('id')}")
        print(f"     Items       : {sc.get('items_imported')}")
        print(f"     Rater-Link  : https://rating-platform.example.org/join/{spec['slug']}")


if __name__ == "__main__":
    main()
