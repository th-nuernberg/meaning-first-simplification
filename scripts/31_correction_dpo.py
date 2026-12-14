#!/usr/bin/env python
"""Korrektur-DPO (Option 1 vom 17.07.): Medium korrigiert offline die
Grammatik der Studenten-Antworten; daraus DPO-Paare
(chosen = korrigierte Antwort, rejected = Studenten-Original).

Motivation: Ministral-3B-Student hat Inhalts-Parität mit dem Lehrer,
verliert aber die Form-Stufe (Grammatikbrüche). Inferenzzeit-Polish mit
dem 3B selbst scheiterte (Register-Regressionen, „Sorgt"-Klasse) — die
Korrektur gehört ins Training. Medium ist der starke Korrektor und läuft
nur offline auf dem Cluster; das Edge-Device bleibt Single-Pass.

Nutzt Prompt + deterministische Guards aus Skript 30 (Zahlen, Markdown,
Länge, Absatz-Überlappung). Paare nur, wo die Korrektur etwas ändert.

  poetry run python scripts/31_correction_dpo.py --limit 10   # Probelauf
  poetry run python scripts/31_correction_dpo.py --parallel 8
"""
import argparse
import glob
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from tqdm import tqdm

from src.llm_client import chat

polish = __import__("30_polish_pass")

BASE = Path(__file__).parent.parent
MEDIUM = "mistralai/Mistral-Medium-3.5-128B"
SHARD_GLOB = str(BASE / "outputs" / "training" / "student_train2000_shard*.json")
CACHE_FILE = BASE / "outputs" / "training" / "grammar_corrections_ministral.json"
OUT_FILE = BASE / "outputs" / "training" / "dpo_pairs_grammar_ministral.jsonl"

_lock = threading.Lock()


def load_student() -> dict:
    merged = {}
    for f in sorted(glob.glob(SHARD_GLOB)):
        merged.update(json.load(open(f)))
    return merged


def load_sources() -> dict:
    from importlib import import_module
    return import_module("11_build_training_data").load_sources()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    student = load_student()
    sources = load_sources()
    print(f"[INFO] {len(student)} Studenten-Antworten aus Shards")

    cache = json.load(open(CACHE_FILE)) if CACHE_FILE.exists() else {}
    items = sorted(student)[: args.limit] if args.limit else sorted(student)
    todo = [i for i in items if i not in cache and student[i].get("final")]

    def work(tid):
        draft = student[tid]["final"]
        out = chat(MEDIUM, polish.SYSTEM,
                   polish.TEMPLATE.format(draft=draft),
                   max_tokens=2048, temperature=0.0)
        if not out:
            return tid, None
        corrected, reason = polish.guard(draft, out.strip())
        return tid, {"corrected": corrected, "guard": reason,
                     "changed": corrected.strip() != draft.strip()}

    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futures = [ex.submit(work, t) for t in todo]
        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc="medium-korrektur"):
            tid, res = fut.result()
            if res is None:
                continue
            with _lock:
                cache[tid] = res
                json.dump(cache, open(CACHE_FILE, "w"),
                          ensure_ascii=False, indent=1)

    pairs, n_changed = [], 0
    for tid in items:
        c = cache.get(tid)
        if not c or tid not in sources:
            continue
        if c["changed"]:
            n_changed += 1
            pairs.append({"id": tid, "source": sources[tid],
                          "chosen": c["corrected"],
                          "rejected": student[tid]["final"]})
    with open(OUT_FILE, "w") as f:
        for row in pairs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[DONE] {n_changed}/{len(items)} korrigiert → {len(pairs)} "
          f"DPO-Paare in {OUT_FILE.name}")


if __name__ == "__main__":
    main()
