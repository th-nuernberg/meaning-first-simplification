#!/usr/bin/env python
"""Datenprovenienz: mappt Message-IDs auf die aggregierten Quelldatensätze.

Beantwortet: Wie viele der EVAL-100 / DEV-100 / TRAIN-Pool-Texte stammen aus
original-deutschen Quellen (KIA, Virtueller Klient) vs. maschinell übersetzten
englischen Datensätzen (ESConv, AnnoMI, HOPE, ...)?

Output: outputs/report/provenance.md + outputs/provenance_map.json
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).parent.parent
COMBINED = Path.home() / ("Development/04_Student_Projects/2025-frank/"
                          "2025-frank-spachvereinfachung/ressources/original_dataset/"
                          "combined_dataset.json")

# Original deutschsprachige Quellen (nicht maschinell übersetzt)
GERMAN_NATIVE = {"KIA", "KIA Mails", "KIA Säule 1", "ViKl", "ViKl-F2F"}


def build_id_map():
    with open(COMBINED) as f:
        convs = json.load(f)
    id2ds = {}
    for c in convs:
        ds = c["dataset"]
        for m in c["messages"]:
            id2ds[m["id"]] = ds
    return id2ds


def classify(ds: str) -> str:
    return "original-deutsch" if ds in GERMAN_NATIVE else "übersetzt (EN→DE)"


def analyze(name, ids, id2ds, lines):
    dsc = Counter(id2ds.get(i, "UNBEKANNT") for i in ids)
    native = sum(n for ds, n in dsc.items() if ds in GERMAN_NATIVE)
    lines.append(f"\n## {name} (n={len(ids)})\n")
    lines.append("| Quelldatensatz | n | Anteil | Kategorie |")
    lines.append("|---|---|---|---|")
    for ds, n in dsc.most_common():
        cat = classify(ds) if ds != "UNBEKANNT" else "?"
        lines.append(f"| {ds} | {n} | {n/len(ids)*100:.0f}% | {cat} |")
    lines.append(f"\n**Original-deutsch: {native}/{len(ids)} ({native/len(ids)*100:.0f}%)**")
    return dsc


def main():
    print("[INFO] Lade combined_dataset.json (115 MB)...")
    id2ds = build_id_map()
    print(f"[INFO] {len(id2ds)} Message-IDs gemappt")
    print(f"[INFO] Datensätze: {Counter(id2ds.values())}")

    with open(BASE / "easylanguage-ai" / "texte_complexity_top100.json") as f:
        top100 = json.load(f)
    with open(BASE / "easylanguage-ai" / "texte_complexity_top500.json") as f:
        top500 = json.load(f)
    ge4 = [json.loads(l) for l in open(BASE / "data" / "texte_complexity_ge4.jsonl")]

    lines = ["# Datenprovenienz der Quelltexte\n",
             "Korpus: Aggregation aus ESConv, Anno-MI, HOPE, Counsel Chat, "
             "Empathetic Dialogues, Psych8k (öffentlich, maschinell übersetzt via "
             "Gemini-2.0-Flash) sowie KIA und Virtueller Klient (projekteigene, "
             "original-deutsche Daten).\n"]

    eval_ids = [int(t["id"]) for t in top100]
    dev_ids = [int(t["id"]) for t in top500[100:200]]
    train_ids = [int(t["id"]) for t in ge4]

    analyze("EVAL-100 (Scenario 177)", eval_ids, id2ds, lines)
    analyze("DEV-100 (Rang 101–200)", dev_ids, id2ds, lines)
    analyze("TRAIN-Pool (Komplexität ≥ 4.0)", train_ids, id2ds, lines)

    out = BASE / "outputs" / "report" / "provenance.md"
    out.write_text("\n".join(lines))
    json.dump({str(k): v for k, v in id2ds.items() if k in set(eval_ids + dev_ids + train_ids)},
              open(BASE / "outputs" / "provenance_map.json", "w"), indent=1)
    print(f"[OK] → {out}")


if __name__ == "__main__":
    main()
