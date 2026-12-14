#!/usr/bin/env python
"""Medium-Teacher für die Destillation: Zero-Shot-Antworten von
Mistral-Medium-3.5 auf dem Train-Split erzeugen und Trainingsdaten bauen.

Hintergrund: Human-Eval C (16.07.) und Judge-v2-Inhaltsstufe bevorzugen
zero-shot-medium klar gegenüber hybrid — der Student soll deshalb vom
besseren Teacher destillieren.

  Schritt 1 (generate): Quelle → Medium-Zero-Shot (gleicher 16-Regeln-Prompt
      wie alle Bedingungen), crash-safe, parallel.
      → outputs/refine/loop_train_zero-shot_medium.json
  Schritt 2 (build): Trainingsdaten mit LAYOUT-NORMALISIERTEN Targets
      (flat = Zeilen zu Absätzen verbunden, wie die human-validierte
      Studie-C-Bedingung):
      SFT:  {id, source, target=medium_flat}
      DPO:  {id, source, chosen=medium_flat, rejected=Small-Erstentwurf}
            (Analog zum alten Rezept final-vs-Erstentwurf; rejected aus
            loop_train_hybrid_mistral.json first_draft. KEINE Judge-
            Verifikation: v1 ist formlastig, Medium wäre Self-Preference.)
      → outputs/training/sft_pairs_medium.jsonl, dpo_pairs_medium.jsonl

Beispiele:
  poetry run python scripts/29_medium_teacher.py --limit 3 --parallel 2
  poetry run python scripts/29_medium_teacher.py --parallel 8
  poetry run python scripts/29_medium_teacher.py --build-only
"""
import argparse
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from tqdm import tqdm

BASE = Path(__file__).parent.parent
MEDIUM = "mistralai/Mistral-Medium-3.5-128B"
GEN_FILE = BASE / "outputs" / "refine" / "loop_train_zero-shot_medium.json"
HYBRID_TRAIN = BASE / "outputs" / "refine" / "loop_train_hybrid_mistral.json"
OUT_DIR = BASE / "outputs" / "training"

_lock = threading.Lock()


def flatten(text: str) -> str:
    """Zeilen-Layout zu Absätzen verbinden — exakt wie die -flat-Dateien
    der EVAL (verifiziert: 100/100 whitespace-identisch)."""
    paras = re.split(r"\n\s*\n", text.strip())
    return "\n\n".join(" ".join(l.strip() for l in p.splitlines() if l.strip())
                       for p in paras if p.strip())


def generate(parallel: int, limit: int | None):
    loop09 = import_module("09_critic_loop")
    from src.refine import actor

    texts = loop09.load_split_texts("train")
    if limit:
        texts = texts[:limit]

    results = json.load(open(GEN_FILE)) if GEN_FILE.exists() else {}
    todo = [t for t in texts if str(t["id"]) not in results]
    print(f"[INFO] Medium-Teacher train: {len(todo)} offen von {len(texts)}")

    def work(t):
        out = actor.generate(t["content"], model=MEDIUM)
        return t["id"], {"final": out, "first_draft": out,
                         "rounds": 0, "converged": True}

    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futures = [ex.submit(work, t) for t in todo]
        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc="medium-teacher"):
            item_id, res = fut.result()
            with _lock:
                results[str(item_id)] = res
                json.dump(results, open(GEN_FILE, "w"),
                          ensure_ascii=False, indent=1)

    ok = sum(1 for r in results.values() if r.get("final"))
    print(f"[DONE] {ok}/{len(results)} erfolgreich → {GEN_FILE.name}")


def build():
    build11 = import_module("11_build_training_data")
    sources = build11.load_sources()
    medium = json.load(open(GEN_FILE))
    hybrid = json.load(open(HYBRID_TRAIN))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sft, dpo, skipped = [], [], 0
    for item_id, r in medium.items():
        if not r.get("final") or item_id not in sources:
            skipped += 1
            continue
        src = sources[item_id]
        target = flatten(r["final"])
        sft.append({"id": item_id, "source": src, "target": target})
        rejected = (hybrid.get(item_id) or {}).get("first_draft")
        if rejected and rejected != target:
            dpo.append({"id": item_id, "source": src,
                        "chosen": target, "rejected": rejected})

    with open(OUT_DIR / "sft_pairs_medium.jsonl", "w") as f:
        for row in sft:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(OUT_DIR / "dpo_pairs_medium.jsonl", "w") as f:
        for row in dpo:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[OK] SFT: {len(sft)} Paare, DPO: {len(dpo)} Paare "
          f"({skipped} übersprungen) → {OUT_DIR}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()

    if not args.build_only:
        generate(args.parallel, args.limit)
    build()


if __name__ == "__main__":
    main()
