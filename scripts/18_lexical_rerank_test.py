#!/usr/bin/env python
"""Machbarkeitstest: Best-of-k-Sampling + lexikalisches Reranking.

Frage: Wie viel lexikalische Vereinfachung (häufigere/einfachere Wörter) ist
erreichbar, wenn man k Kandidaten sampelt und den lexikalisch einfachsten
nimmt — statt eines einzelnen Drafts bei Produktions-Temperatur?

Bedingungen pro Quelltext:
  baseline : 1 Draft bei T=0.3 (Produktions-Setting des Aktors)
  sampled  : Mittelwert über k Drafts bei T=0.9 (Erwartungswert ohne Reranking)
  reranked : bester der k Drafts nach lexikalischem Score, mit
             Bedeutungserhalt-Guard (semantic similarity >= --sim-guard)
  oracle   : bester der k Drafts ohne Guard (obere Schranke)

Lexikalischer Score (wordfreq, Zipf-Skala 0-8):
  rare_share        : Anteil Inhaltswörter (>=4 Zeichen) mit Zipf < 3.0
  zipf_mean_content : mittlere Zipf-Frequenz der Inhaltswörter

Beispiel:
  poetry run python scripts/18_lexical_rerank_test.py --limit 12 --k 6 --parallel 4
"""
import argparse
import json
import statistics
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tqdm import tqdm

from src.metrics.lexical import lexical_score
from src.metrics.meaning import score_semantic_similarity
from src.metrics.simplicity import score_simplicity
from src.refine.actor import DEFAULT_ACTOR, generate

BASE = Path(__file__).parent.parent

_lock = threading.Lock()


def load_split_texts(split: str) -> list[dict]:
    splits = json.load(open(BASE / "data" / "splits.json"))
    key = {"eval": "eval_100", "dev": "dev_100", "train": "train"}[split]
    ids = set(splits[key])

    texts = {}
    with open(BASE / "easylanguage-ai" / "texte_complexity_top500.json") as f:
        for t in json.load(f):
            texts[int(t["id"])] = t["content"]
    for line in open(BASE / "data" / "texte_complexity_ge4.jsonl"):
        t = json.loads(line)
        texts[int(t["id"])] = t["content"]

    out = [{"id": i, "content": texts[i]} for i in ids if i in texts]
    return sorted(out, key=lambda t: t["id"])


def score_candidate(source: str, draft: str) -> dict:
    lex = lexical_score(draft)
    simp = score_simplicity(draft)
    sim = score_semantic_similarity(source, draft)
    return {
        "text": draft,
        "zipf_mean_content": lex["zipf_mean_content"],
        "rare_share": lex["rare_share"],
        "rare_words": lex["rare_words"],
        "wstf": simp["wiener_sachtextformel"],
        "semantic_similarity": sim["semantic_similarity"],
    }


def rank_key(c: dict) -> tuple:
    # primär: wenige seltene Wörter; sekundär: hohe mittlere Frequenz
    return (c["rare_share"], -c["zipf_mean_content"])


def process_text(item: dict, k: int, temp_sample: float, sim_guard: float,
                 actor: str) -> dict | None:
    source = item["content"]

    baseline_draft = generate(source, model=actor, temperature=0.3)
    drafts = [generate(source, model=actor, temperature=temp_sample) for _ in range(k)]
    drafts = [d for d in drafts if d]
    if not baseline_draft or not drafts:
        return None

    with _lock:  # HF-Pipelines/Encoder sind nicht threadsafe
        baseline = score_candidate(source, baseline_draft)
        cands = [score_candidate(source, d) for d in drafts]

    guarded = [c for c in cands if c["semantic_similarity"] >= sim_guard]
    oracle = min(cands, key=rank_key)
    reranked = min(guarded, key=rank_key) if guarded else None

    return {
        "id": item["id"],
        "source_lex": lexical_score(source),
        "baseline": baseline,
        "candidates": cands,
        "n_guard_passed": len(guarded),
        "reranked": reranked,
        "oracle": oracle,
    }


def aggregate(results: list[dict], key: str, metric: str) -> float:
    vals = [r[key][metric] for r in results if r.get(key)]
    return statistics.mean(vals) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["eval", "dev", "train"], default="dev")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--temp-sample", type=float, default=0.9)
    ap.add_argument("--sim-guard", type=float, default=0.85)
    ap.add_argument("--actor", default=DEFAULT_ACTOR)
    ap.add_argument("--parallel", type=int, default=4)
    args = ap.parse_args()

    texts = load_split_texts(args.split)[: args.limit]
    print(f"{len(texts)} Texte ({args.split}), k={args.k}, "
          f"T_sample={args.temp_sample}, sim-guard={args.sim_guard}")

    results = []
    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futs = {ex.submit(process_text, t, args.k, args.temp_sample,
                          args.sim_guard, args.actor): t["id"] for t in texts}
        for fut in tqdm(as_completed(futs), total=len(futs)):
            r = fut.result()
            if r:
                results.append(r)

    out_path = BASE / "outputs" / "lexical_rerank_test.json"
    with open(out_path, "w") as f:
        json.dump({"args": vars(args), "results": results}, f,
                  ensure_ascii=False, indent=1)

    # Variante "sampled": Erwartungswert über alle Kandidaten
    for r in results:
        r["sampled"] = {
            m: statistics.mean(c[m] for c in r["candidates"])
            for m in ("rare_share", "zipf_mean_content", "wstf",
                      "semantic_similarity")
        }

    print(f"\nn={len(results)}  (Guard bestanden: "
          f"{statistics.mean(r['n_guard_passed'] for r in results):.1f}/{args.k} Kandidaten im Mittel)")
    print(f"{'':12}{'rare_share':>11}{'zipf_mean':>11}{'WSTF':>8}{'sem_sim':>9}")
    for cond in ("baseline", "sampled", "reranked", "oracle"):
        print(f"{cond:<12}"
              f"{aggregate(results, cond, 'rare_share'):>11.3f}"
              f"{aggregate(results, cond, 'zipf_mean_content'):>11.3f}"
              f"{aggregate(results, cond, 'wstf'):>8.2f}"
              f"{aggregate(results, cond, 'semantic_similarity'):>9.3f}")

    n_win = sum(1 for r in results
                if r["reranked"] and rank_key(r["reranked"]) < rank_key(r["baseline"]))
    print(f"\nReranked lexikalisch besser als Baseline: {n_win}/{len(results)} Texten")
    print(f"Details: {out_path}")


if __name__ == "__main__":
    main()
