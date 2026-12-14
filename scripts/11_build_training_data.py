#!/usr/bin/env python
"""Baut SFT- und DPO-Trainingsdaten aus den Critic-Loop-Trajektorien.

  SFT:  Quelle → final akzeptierte Vereinfachung (Constitutional-AI-Destillation)
  DPO:  (chosen = final, rejected = Erstentwurf) — nur wenn sich beide
        unterscheiden UND der Judge die Revision bevorzugt (--verify-judge).

Input:  outputs/refine/loop_train_hybrid_<actor>.json
Output: outputs/training/sft_pairs.jsonl, outputs/training/dpo_pairs.jsonl
"""
import argparse
import json
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from tqdm import tqdm

BASE = Path(__file__).parent.parent
RANDOM_SEED = 42
_lock = threading.Lock()


def load_sources() -> dict:
    texts = {}
    for t in json.load(open(BASE / "easylanguage-ai" / "texte_complexity_top500.json")):
        texts[str(t["id"])] = t["content"]
    for line in open(BASE / "data" / "texte_complexity_ge4.jsonl"):
        t = json.loads(line)
        texts.setdefault(str(t["id"]), t["content"])
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop-file", default="outputs/refine/loop_train_hybrid_mistral.json")
    ap.add_argument("--verify-judge", action="store_true",
                    help="DPO-Paare vom GPT-Judge verifizieren lassen (empfohlen)")
    ap.add_argument("--parallel", type=int, default=10)
    args = ap.parse_args()

    results = json.load(open(BASE / args.loop_file))
    sources = load_sources()
    out_dir = BASE / "outputs" / "training"
    out_dir.mkdir(parents=True, exist_ok=True)

    sft, dpo_candidates = [], []
    for item_id, r in results.items():
        if not r.get("final") or item_id not in sources:
            continue
        src = sources[item_id]
        sft.append({"id": item_id, "source": src, "target": r["final"]})
        first = r.get("first_draft")
        if first and first != r["final"]:
            dpo_candidates.append({"id": item_id, "source": src,
                                   "chosen": r["final"], "rejected": first})

    with open(out_dir / "sft_pairs.jsonl", "w") as f:
        for row in sft:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[OK] SFT: {len(sft)} Paare → sft_pairs.jsonl")

    if args.verify_judge and dpo_candidates:
        sys.path.insert(0, str(BASE / "scripts"))
        from importlib import import_module
        eval10 = import_module("10_eval_conditions")

        verified = []
        cache_file = out_dir / "dpo_verify_cache.json"
        cache = json.load(open(cache_file)) if cache_file.exists() else {}

        def work(c):
            if c["id"] in cache:
                return c["id"], cache[c["id"]]
            rng = random.Random(RANDOM_SEED + int(c["id"]))
            chosen_first = rng.random() < 0.5
            first = c["chosen"] if chosen_first else c["rejected"]
            second = c["rejected"] if chosen_first else c["chosen"]
            v = eval10.judge_duel(c["source"], first, second)
            if v is None:
                return c["id"], None
            chosen_wins = (v == "first") == chosen_first
            return c["id"], chosen_wins

        with ThreadPoolExecutor(max_workers=args.parallel) as ex:
            futures = {ex.submit(work, c): c for c in dpo_candidates}
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Judge-Verify"):
                cid, ok = fut.result()
                with _lock:
                    cache[cid] = ok
                    json.dump(cache, open(cache_file, "w"))
        verified = [c for c in dpo_candidates if cache.get(c["id"])]
        rejected_n = sum(1 for c in dpo_candidates if cache.get(c["id"]) is False)
        print(f"[INFO] Judge bestätigt {len(verified)}/{len(dpo_candidates)} "
              f"(abgelehnt: {rejected_n})")
        dpo = verified
    else:
        dpo = dpo_candidates

    with open(out_dir / "dpo_pairs.jsonl", "w") as f:
        for row in dpo:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[OK] DPO: {len(dpo)} Paare → dpo_pairs.jsonl")


if __name__ == "__main__":
    main()
