#!/usr/bin/env python
"""Judge-Duelle mit unabhängigem Evaluator (war weder Critic noch Datenfilter).

Antwort auf den Zirkularitäts-Einwand: GPT-OSS-120B ist Rule-Critic, DPO-Filter
und Evaluator zugleich. Dieses Skript wiederholt die Duelle mit einem Judge,
der an keiner Stelle der Pipeline beteiligt war (Default Llama-3.3-70B).

Da Llama-3.3-70B laut eigenem Swap-Audit stark positionsbiased ist (86.9% Pos-1),
wird jedes Duell in BEIDEN Reihenfolgen gestellt:
  - beide Orders einig  → Winner
  - Orders widersprechen → Tie (positionsgetrieben, kein Signal)

Beispiel:
  poetry run python scripts/10b_independent_judge_duel.py \
      --split eval --a zero-shot --b hybrid --actor mistral --parallel 10
"""
import argparse
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tqdm import tqdm

BASE = Path(__file__).parent.parent
DEFAULT_JUDGE = "meta-llama/Llama-3.3-70B-Instruct"

# English (reference; German below is what runs):
# "You are an expert in Easy Language (plain German) and evaluate texts according
#  to the 16 simplification rules."
SYSTEM = ("Du bist Experte für Einfache Sprache und bewertest Texte nach den "
          "16 Vereinfachungsregeln.")

# English (reference; German below is what runs):
#   Original text:
#   {source}
#
#   The 16 rules of Easy Language:
#   {rules}
#
#   Two simplifications of the same original. Which one complies better with the 16 rules?
#   Note also: Do not omit any content, do not add anything, preserve the meaning.
#
#   Text A:
#   {text_a}
#
#   Text B:
#   {text_b}
#
#   Answer ONLY with the letter of the better text: A or B
TEMPLATE = """Originaltext:
{source}

Die 16 Regeln der Einfachen Sprache:
{rules}

Zwei Vereinfachungen desselben Originals. Welche hält die 16 Regeln besser ein?
Beachte auch: Keine Inhalte weglassen, nichts hinzufügen, Bedeutung erhalten.

Text A:
{text_a}

Text B:
{text_b}

Antworte NUR mit dem Buchstaben des besseren Textes: A oder B"""

_lock = threading.Lock()
_rules = (BASE / "prompts" / "simplification_simple.md").read_text()


def judge_once(judge: str, source: str, first: str, second: str) -> str | None:
    """'first'/'second' bezogen auf Präsentationsreihenfolge, None bei Parse-Fehler."""
    from src.llm_client import chat
    content = chat(judge, SYSTEM,
                   TEMPLATE.format(source=source, rules=_rules,
                                   text_a=first, text_b=second),
                   max_tokens=4096, temperature=0.0)
    if not content:
        return None
    m = re.search(r"\b([AB])\b", content.strip()[::-1])  # letzter Buchstabe
    if not m:
        return None
    return "first" if m.group(1) == "A" else "second"


def judge_both_orders(judge: str, source: str, a: str, b: str) -> dict | None:
    """Duell in beiden Reihenfolgen. winner in {'a','b','tie'} oder None."""
    v1 = judge_once(judge, source, a, b)   # a zuerst
    v2 = judge_once(judge, source, b, a)   # b zuerst
    if v1 is None or v2 is None:
        return None
    w1 = "a" if v1 == "first" else "b"
    w2 = "b" if v2 == "first" else "a"
    winner = w1 if w1 == w2 else "tie"
    return {"winner": winner, "order_ab": w1, "order_ba": w2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--actor", default="mistral")
    ap.add_argument("--judge", default=DEFAULT_JUDGE)
    ap.add_argument("--file-a", default=None)
    ap.add_argument("--file-b", default=None)
    ap.add_argument("--parallel", type=int, default=10)
    args = ap.parse_args()

    def load(cond, explicit):
        f = (BASE / explicit) if explicit else (
            BASE / "outputs" / "refine" / f"loop_{args.split}_{cond}_{args.actor}.json")
        return json.load(open(f))

    res_a, res_b = load(args.a, args.file_a), load(args.b, args.file_b)
    texts = {}
    for t in json.load(open(BASE / "easylanguage-ai" / "texte_complexity_top500.json")):
        texts[str(t["id"])] = t["content"]
    for extra in ["texte_complexity_ge4.jsonl", "native_50.jsonl"]:
        p = BASE / "data" / extra
        if not p.exists():
            continue
        for line in open(p):
            t = json.loads(line)
            texts.setdefault(str(t["id"]), t["content"])

    common = [i for i in res_a if i in res_b
              and res_a[i].get("final") and res_b[i].get("final") and i in texts]
    print(f"[INFO] {len(common)} Items mit beiden Bedingungen")

    judge_tag = args.judge.split("/")[-1].split("-")[0].lower()
    out_file = (BASE / "outputs" / "refine" /
                f"duel_{args.split}_{args.a}_vs_{args.b}_{args.actor}_judge-{judge_tag}.json")
    duels = json.load(open(out_file)) if out_file.exists() else {}

    def work(item_id):
        res = judge_both_orders(args.judge, texts[item_id],
                                res_a[item_id]["final"], res_b[item_id]["final"])
        return item_id, res

    todo = [i for i in common if i not in duels]
    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futures = [ex.submit(work, i) for i in todo]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Duelle"):
            item_id, res = fut.result()
            if res:
                with _lock:
                    duels[item_id] = res
                    json.dump(duels, open(out_file, "w"), indent=1)

    wins_b = sum(1 for d in duels.values() if d["winner"] == "b")
    wins_a = sum(1 for d in duels.values() if d["winner"] == "a")
    ties = sum(1 for d in duels.values() if d["winner"] == "tie")
    decided = wins_a + wins_b
    from src.stats import bootstrap_ci_winrate
    if decided:
        rate, lo, hi = bootstrap_ci_winrate(wins_b, decided)
        print(f"[DONE] Judge {args.judge}: {args.b} gewinnt {wins_b}/{decided} "
              f"entschiedene = {rate*100:.0f}% [CI {lo*100:.0f}–{hi*100:.0f}%], "
              f"{ties} Ties (Positions-Flips) von {len(duels)} → {out_file}")


if __name__ == "__main__":
    main()
