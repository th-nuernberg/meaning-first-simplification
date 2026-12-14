#!/usr/bin/env python
"""Judge-Duelle: vergleicht zwei Bedingungen paarweise pro Item.

Für jedes Item werden die Outputs zweier Bedingungen dem validierten
GPT-OSS-120B-Judge (16-Regeln-Pairwise) in randomisierter Reihenfolge
vorgelegt. Naive Einzelabfrage (kein Swap) — laut eigener Bias-Analyse
ist GPT-OSS-120B nahezu positionsneutral (Pos-1 56.7%).

Beispiel:
  poetry run python scripts/10_eval_conditions.py \
      --split dev --a zero-shot --b hybrid --actor mistral --parallel 10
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
JUDGE_MODEL = "openai/gpt-oss-120b"
RANDOM_SEED = 42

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


def judge_duel(source: str, first: str, second: str) -> str | None:
    """Gibt 'first'/'second' zurück (bezogen auf Übergabereihenfolge)."""
    from src.llm_client import chat
    rules = (BASE / "prompts" / "simplification_simple.md").read_text()
    content = chat(JUDGE_MODEL, SYSTEM,
                   TEMPLATE.format(source=source, rules=rules,
                                   text_a=first, text_b=second),
                   max_tokens=4096, temperature=0.0)
    if not content:
        return None
    m = re.search(r"\b([AB])\b", content.strip()[::-1])  # letzter Buchstabe
    if not m:
        return None
    return "first" if m.group(1) == "A" else "second"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--a", required=True, help="Bedingung A (z.B. zero-shot)")
    ap.add_argument("--b", required=True, help="Bedingung B (z.B. hybrid)")
    ap.add_argument("--actor", default="mistral", help="Aktor-Tag im Dateinamen")
    ap.add_argument("--file-a", default=None, help="expliziter Pfad für Bedingung A")
    ap.add_argument("--file-b", default=None, help="expliziter Pfad für Bedingung B")
    ap.add_argument("--parallel", type=int, default=10)
    args = ap.parse_args()

    def load(cond, explicit):
        f = (BASE / explicit) if explicit else (
            BASE / "outputs" / "refine" / f"loop_{args.split}_{cond}_{args.actor}.json")
        return json.load(open(f))

    res_a, res_b = load(args.a, args.file_a), load(args.b, args.file_b)
    texts = {}
    for fn in ["texte_complexity_top500.json"]:
        for t in json.load(open(BASE / "easylanguage-ai" / fn)):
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

    out_file = (BASE / "outputs" / "refine" /
                f"duel_{args.split}_{args.a}_vs_{args.b}_{args.actor}.json")
    duels = json.load(open(out_file)) if out_file.exists() else {}

    def work(item_id):
        rng = random.Random(RANDOM_SEED + int(item_id))
        a_first = rng.random() < 0.5
        first = res_a[item_id]["final"] if a_first else res_b[item_id]["final"]
        second = res_b[item_id]["final"] if a_first else res_a[item_id]["final"]
        verdict = judge_duel(texts[item_id], first, second)
        if verdict is None:
            return item_id, None
        winner = ("a" if verdict == "first" else "b") if a_first else \
                 ("b" if verdict == "first" else "a")
        return item_id, {"winner": winner, "a_first": a_first}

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
    total = len(duels)
    from src.stats import bootstrap_ci_winrate
    rate, lo, hi = bootstrap_ci_winrate(wins_b, total)
    print(f"[DONE] {args.b} gewinnt {wins_b}/{total} = {rate*100:.0f}% "
          f"[CI {lo*100:.0f}–{hi*100:.0f}%] → {out_file}")


if __name__ == "__main__":
    main()
