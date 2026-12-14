#!/usr/bin/env python
"""Critic-Refine-Loop über einen Split ausführen (crash-safe, parallel).

Beispiele:
  poetry run python scripts/09_critic_loop.py --split dev --limit 20 --parallel 4
  poetry run python scripts/09_critic_loop.py --split dev --condition zero-shot
  poetry run python scripts/09_critic_loop.py --split train --parallel 10

Bedingungen:
  zero-shot   : nur Erstentwurf, keine Kritik (Baseline C0)
  tool-only   : Tool-Kritiker + Faithfulness (C1)
  rule-only   : nur LLM-Regel-Kritiker (C2)
  hybrid      : alle drei Ebenen (C3, Default)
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

CONDITIONS = {
    "zero-shot": dict(max_rounds=0, use_tool_critic=False, use_rule_critic=False,
                      use_faithfulness=False),
    "tool-only": dict(use_rule_critic=False),
    "rule-only": dict(use_tool_critic=False, use_faithfulness=False),
    "hybrid": {},
    # C4: hybrid + Coverage-Kritiker (Kernbotschaften-Erhalt, Umkehrrichtung
    # zum Gate) — schliesst den Auslassungs-Blindfleck operativ.
    "hybrid-coverage": dict(use_coverage_critic=True),
    # C5: alle drei Problembausteine der Vereinfachung adressiert —
    # 1. Fachwoerter (Lexik-Kritiker), 2. Auslassung (Coverage-Kritiker),
    # 3. Halluzination (satzgenaue Gate-Befunde, LLM-bestaetigt).
    "hybrid-full": dict(use_coverage_critic=True, use_lexical_critic=True,
                        use_hallucination_findings=True),
    # C5b: wie hybrid-full, plus Konfliktregel (Original-Fachwoerter behalten
    # + erklaeren statt ersetzen) und Befund-Deckelung mit Prioritaet
    # Halluzination > Coverage > Tool > Lexik > Regeln.
    "hybrid-full-v2": dict(use_coverage_critic=True, use_lexical_critic=True,
                           use_hallucination_findings=True, feedback_cap=6),
}

_lock = threading.Lock()


def load_split_texts(split: str) -> list[dict]:
    splits = json.load(open(BASE / "data" / "splits.json"))
    key = {"eval": "eval_100", "dev": "dev_100", "train": "train",
           "human30": "human_30", "native50": "native_50"}[split]
    ids = set(splits[key])

    texts = {}
    with open(BASE / "easylanguage-ai" / "texte_complexity_top500.json") as f:
        for t in json.load(f):
            texts[int(t["id"])] = t["content"]
    for extra in ["texte_complexity_ge4.jsonl", "native_50.jsonl"]:
        p = BASE / "data" / extra
        if p.exists():
            for line in open(p):
                t = json.loads(line)
                texts[int(t["id"])] = t["content"]

    out = [{"id": i, "content": texts[i]} for i in ids if i in texts]
    missing = len(ids) - len(out)
    if missing:
        print(f"[WARN] {missing} IDs ohne Quelltext")
    return sorted(out, key=lambda t: t["id"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["eval", "dev", "train", "human30", "native50"],
                    required=True)
    ap.add_argument("--condition", choices=list(CONDITIONS), default="hybrid")
    ap.add_argument("--actor", default=None, help="Aktor-Modell-ID (Default Mistral-3.2)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--seed-from", default=None,
                    help="Loop-Datei, deren finale Drafts als Erstentwurf dienen "
                         "(z.B. outputs/refine/loop_dev_zero-shot_mistral.json)")
    args = ap.parse_args()

    from src.refine import loop, actor as actor_mod
    actor_model = args.actor or actor_mod.DEFAULT_ACTOR

    # Modelle im Hauptthread vorwärmen — lazy Imports von transformers sind
    # nicht threadsafe (ImportError-Race bei parallelem Erstimport)
    if args.condition != "zero-shot":
        from src.critics import tool_critic as _tc, faithfulness_gate as _fg
        _tc.critique("Das ist ein Test.")
        _fg.critique("Das ist ein Test.", "Das ist ein Test.")

    texts = load_split_texts(args.split)
    if args.limit:
        texts = texts[: args.limit]

    actor_tag = actor_model.split("/")[-1].split("-")[0].lower()
    out_file = (BASE / "outputs" / "refine" /
                f"loop_{args.split}_{args.condition}_{actor_tag}.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    results = json.load(open(out_file)) if out_file.exists() else {}

    todo = [t for t in texts if str(t["id"]) not in results]
    print(f"[INFO] {args.split}/{args.condition}: {len(todo)} offen von {len(texts)} "
          f"(Aktor {actor_model})")

    cond_kwargs = dict(CONDITIONS[args.condition])
    if "max_rounds" not in cond_kwargs:
        cond_kwargs["max_rounds"] = args.max_rounds

    seeds = {}
    if args.seed_from:
        seed_data = json.load(open(BASE / args.seed_from))
        seeds = {i: r["final"] for i, r in seed_data.items() if r.get("final")}
        print(f"[INFO] {len(seeds)} Seed-Drafts aus {args.seed_from}")

    def work(t):
        return t["id"], loop.run_item(t["content"], actor_model=actor_model,
                                      seed_draft=seeds.get(str(t["id"])),
                                      **cond_kwargs)

    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futures = [ex.submit(work, t) for t in todo]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=args.condition):
            item_id, res = fut.result()
            with _lock:
                results[str(item_id)] = res
                json.dump(results, open(out_file, "w"), ensure_ascii=False, indent=1)

    done = sum(1 for r in results.values() if r.get("final"))
    conv = sum(1 for r in results.values() if r.get("converged"))
    rounds = [r.get("rounds", 0) for r in results.values() if r.get("final")]
    print(f"[DONE] {done}/{len(results)} erfolgreich, {conv} konvergiert, "
          f"Ø Runden {sum(rounds)/max(len(rounds),1):.2f} → {out_file}")


if __name__ == "__main__":
    main()
