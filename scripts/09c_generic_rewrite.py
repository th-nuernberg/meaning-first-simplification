#!/usr/bin/env python
"""Baseline 'generischer Rewrite ohne Critic-Feedback' (Self-Refine-Kontrolle).

Reviewer-Ablation: Isoliert, ob die Loop-Gewinne vom INHALT des
Critic-Feedbacks kommen oder schon vom bloßen zweiten Überarbeitungsschritt.
Nimmt die Zero-Shot-Drafts (Seeds) und erzeugt genau EINE Revision mit
generischer Aufforderung statt Critic-Befunden. Output im Loop-Format,
damit scripts/10_eval_conditions.py direkt Duelle fahren kann
(Bedingung "generic-rewrite").

  poetry run python scripts/09c_generic_rewrite.py --split eval --parallel 8
"""
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tqdm import tqdm

BASE = Path(__file__).parent.parent

GENERIC_FEEDBACK = [
    "Prüfe die Vereinfachung noch einmal sorgfältig gegen alle 16 Regeln "
    "und verbessere sie, wo möglich."
]

_lock = threading.Lock()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--actor", default=None)
    ap.add_argument("--parallel", type=int, default=8)
    args = ap.parse_args()

    from src.refine import actor as actor_mod
    actor_model = args.actor or actor_mod.DEFAULT_ACTOR

    seed_file = BASE / "outputs" / "refine" / f"loop_{args.split}_zero-shot_mistral.json"
    seeds = json.load(open(seed_file))

    texts = {}
    for t in json.load(open(BASE / "easylanguage-ai" / "texte_complexity_top500.json")):
        texts[str(t["id"])] = t["content"]
    for extra in ["texte_complexity_ge4.jsonl", "native_50.jsonl"]:
        p = BASE / "data" / extra
        if p.exists():
            for line in open(p):
                t = json.loads(line)
                texts.setdefault(str(t["id"]), t["content"])

    out_file = (BASE / "outputs" / "refine" /
                f"loop_{args.split}_generic-rewrite_mistral.json")
    results = json.load(open(out_file)) if out_file.exists() else {}

    todo = [i for i, r in seeds.items()
            if r.get("final") and i in texts and i not in results]
    print(f"[INFO] {args.split}/generic-rewrite: {len(todo)} offen")

    def work(item_id):
        draft = seeds[item_id]["final"]
        rev = actor_mod.revise(texts[item_id], draft, GENERIC_FEEDBACK,
                               model=actor_model)
        return item_id, {"first_draft": draft, "final": rev or draft,
                         "rounds": 1, "converged": rev is not None}

    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futures = [ex.submit(work, i) for i in todo]
        for fut in tqdm(as_completed(futures), total=len(futures)):
            item_id, res = fut.result()
            with _lock:
                results[item_id] = res
                json.dump(results, open(out_file, "w"), ensure_ascii=False, indent=1)

    n_changed = sum(1 for r in results.values()
                    if r["final"].strip() != r["first_draft"].strip())
    print(f"[DONE] {len(results)} Items, {n_changed} verändert → {out_file}")


if __name__ == "__main__":
    main()
