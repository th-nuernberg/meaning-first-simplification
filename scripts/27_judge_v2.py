#!/usr/bin/env python
"""Script 27: Judge-v2 — zweidimensionales Duell-Urteil (Inhalt vor Form).

Diagnose (2026-07-16, Sonden A+B): Der validierte GPT-OSS-Judge appliziert
die 16 Regeln treu — und die sind formlastig. In seinen eigenen Begruendungen
dominieren Regel 9/15/16 (Satzebene); "keine Inhalte weglassen" steht zwar im
Prompt, taucht aber in keiner Begruendung auf. Er ERKENNT inhaltliche
Ueberlegenheit des Verlierers ("PTBS erhoeht die medizinische Praezision")
und gewichtet sie null. Dosis-Wirkung: hybrid gewinnt 60% bei kleinem
Satzlaengen-Delta, 88% bei grossem. Kurz != besser — also lexikographisch:

  Stufe 1 (Inhalt, entscheidet bei klarem Unterschied):
    Kernbotschaften-Erhalt (Coverage-Instrument, Llama-bestaetigt, dreistufig)
    minus Malus fuer bestaetigte Halluzinationen (Gate, Llama-bestaetigt).
  Stufe 2 (Form, nur bei Inhalts-Paritaet):
    das bestehende 16-Regeln-Duell (GPT-OSS, randomisierte Reihenfolge).

Die Stufen nutzen die vom Judge entkoppelten Instrumente (Llama) — Stufe 2
bleibt der human-validierte Form-Judge. Jedes Urteil dokumentiert, welche
Stufe entschieden hat.

  poetry run python scripts/27_judge_v2.py --a hybrid \
      --file-a outputs/refine/loop_eval_hybrid_mistral.json \
      --b zero-shot-medium-flat \
      --file-b outputs/refine/loop_eval_zero-shot_medium-flat.json --limit 10
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

BASE = Path(__file__).parent.parent
CONTENT_MARGIN = 0.10   # |Delta content_score| darueber: Inhalt entscheidet
HALLUC_PENALTY = 0.10   # Malus je bestaetigter Halluzination
RANDOM_SEED = 42


def content_score(source: str, text: str) -> dict:
    """Inhaltsdimension eines Textes: Botschafts-Erhalt minus Halluzinationen."""
    from src.critics import coverage_critic, faithfulness_gate

    cov = coverage_critic.critique(source, text)
    m = cov["metrics"]
    n = max(m["n_messages"], 1)
    erhalten = n - m["n_missing"] - m["n_weak"]
    cov_score = (erhalten + 0.5 * m["n_weak"]) / n
    gate = faithfulness_gate.critique(source, text, per_sentence=True)
    n_hall = gate["metrics"].get("n_hallucination_findings", 0)
    return {
        "score": cov_score - HALLUC_PENALTY * n_hall,
        "coverage": round(cov_score, 3),
        "n_messages": m["n_messages"],
        "n_missing": m["n_missing"],
        "n_weak": m["n_weak"],
        "n_hallucinations": n_hall,
    }


def form_votes(source: str, text_a: str, text_b: str,
               rng: random.Random, n_reps: int = 3) -> list[str]:
    """3-Rep-Form-Urteile (der Einzel-Call flippt — gemessene 21/100)."""
    sys.path.insert(0, str(BASE / "scripts"))
    import importlib
    eval10 = importlib.import_module("10_eval_conditions")
    votes = []
    for _ in range(n_reps):
        if rng.random() < 0.5:
            first, second, mapping = text_a, text_b, {"first": "a", "second": "b"}
        else:
            first, second, mapping = text_b, text_a, {"first": "b", "second": "a"}
        v = eval10.judge_duel(source, first, second)
        if v in mapping:
            votes.append(mapping[v])
    return votes


def judge_v2(source: str, text_a: str, text_b: str, rng: random.Random) -> dict:
    """Speichert Inhalts-Scores UND Form-Votes — der Sieger ist damit fuer
    beliebige Margins post-hoc berechenbar (Sensitivitaetsanalyse ohne
    neue API-Calls)."""
    ca = content_score(source, text_a)
    cb = content_score(source, text_b)
    delta = ca["score"] - cb["score"]
    votes = form_votes(source, text_a, text_b, rng)
    rec = {"content_a": ca, "content_b": cb, "delta": round(delta, 3),
           "form_votes": votes}
    rec.update(decide(rec, CONTENT_MARGIN))
    return rec


def decide(rec: dict, margin: float) -> dict:
    """Sieger unter gegebener Margin aus gespeicherten Werten."""
    if abs(rec["delta"]) > margin:
        return {"winner": "a" if rec["delta"] > 0 else "b", "stage": "inhalt"}
    votes = rec.get("form_votes", [])
    a = votes.count("a")
    b = votes.count("b")
    if a == b:
        return {"winner": None, "stage": "form-tie"}
    return {"winner": "a" if a > b else "b", "stage": "form"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--file-a", required=True)
    ap.add_argument("--file-b", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--items", nargs="*", default=None,
                    help="explizite Item-IDs (Default: alle gemeinsamen)")
    ap.add_argument("--parallel", type=int, default=4)
    args = ap.parse_args()

    res_a = json.load(open(BASE / args.file_a))
    res_b = json.load(open(BASE / args.file_b))
    texts = {}
    for t in json.load(open(BASE / "easylanguage-ai" / "texte_complexity_top500.json")):
        texts[str(t["id"])] = t["content"]
    for extra in ["texte_complexity_ge4.jsonl", "native_50.jsonl"]:
        p = BASE / "data" / extra
        if p.exists():
            for line in open(p):
                t = json.loads(line)
                texts.setdefault(str(t["id"]), t["content"])

    common = sorted(i for i in res_a if i in res_b and i in texts
                    and res_a[i].get("final") and res_b[i].get("final"))
    if args.items:
        common = [i for i in common if i in set(args.items)]
    if args.limit:
        common = common[: args.limit]
    print(f"[INFO] {len(common)} Items, Margin {CONTENT_MARGIN}, "
          f"Halluzinations-Malus {HALLUC_PENALTY}")

    out_file = (BASE / "outputs" / "refine" /
                f"duelv2_eval_{args.a}_vs_{args.b}.json")
    verdicts = json.load(open(out_file)) if out_file.exists() else {}

    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed
    lock = threading.Lock()
    todo = [i for i in common if i not in verdicts]

    def work(i):
        # item-deterministischer RNG: reproduzierbare Reihenfolgen, threadsicher
        rng = random.Random(f"{RANDOM_SEED}:{i}")
        return i, judge_v2(texts[i], res_a[i]["final"], res_b[i]["final"], rng)

    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        for fut in as_completed([ex.submit(work, i) for i in todo]):
            i, v = fut.result()
            with lock:
                verdicts[i] = v
                json.dump(verdicts, open(out_file, "w"), ensure_ascii=False, indent=1)
            print(f"  {i}: {('A='+args.a) if v['winner']=='a' else ('B='+args.b) if v['winner']=='b' else 'tie'}"
                  f"  [{v['stage']}]  Δcontent={v['delta']:+.2f}"
                  f"  (A: cov {v['content_a']['coverage']}, hall {v['content_a']['n_hallucinations']}"
                  f" | B: cov {v['content_b']['coverage']}, hall {v['content_b']['n_hallucinations']})")

    print(f"\n[DONE] → {out_file}")
    print("Margin-Sensitivität (post-hoc aus gespeicherten Werten):")
    for margin in (0.05, 0.10, 0.15):
        wa = wb = st = 0
        for v in verdicts.values():
            d = decide(v, margin)
            if d["winner"] == "a":
                wa += 1
            elif d["winner"] == "b":
                wb += 1
            st += d["stage"] == "inhalt"
        print(f"  Margin {margin:.2f}: {args.b} gewinnt {wb}/{wa+wb} "
              f"({st}/{len(verdicts)} per Inhalt)")


if __name__ == "__main__":
    main()
