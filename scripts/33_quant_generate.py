#!/usr/bin/env python
"""Inferenz des Q4-quantisierten Studenten über einen llama-server.

Gegenstück zu 14_student_generate.py für das GGUF-Q4-Deployment-Format
(Smartphone-Perspektive): identischer Systemprompt, identisches
User-Template, identische Regeln-Datei, greedy (temperature 0),
gleiches Output-Format — damit 27_judge_v2.py direkt H2H gegen die
unquantisierte Referenz duellieren kann.

Abweichung beim Degenerations-Fallback (dokumentiert): transformers'
no_repeat_ngram_size existiert in llama.cpp nicht; Items mit
nachgewiesener Satz-Schleife (>= --degen-threshold identische Sätze)
werden stattdessen mit dem DRY-Sampler re-dekodiert (nächster Verwandter:
bestraft exakte N-Gramm-Wiederholung). Saubere Items bleiben pures Greedy.
Jedes Item vermerkt, ob der Fallback griff.

Erwartet einen laufenden llama-server (OpenAI-kompatibel, --jinja), z. B.:
  llama-server -m model-Q4_K_M.gguf --jinja -c 8192 --port 8090
"""
import argparse
import collections
import json
import re
import time
import urllib.request
from pathlib import Path

# English (reference; German below is what runs):
#   You are an expert in Easy Language (plain German) and simplify psychosocial
#   counselling texts according to the 16 simplification rules.
SYSTEM = ("Du bist Experte für Einfache Sprache und vereinfachst psychosoziale "
          "Beratungstexte nach den 16 Vereinfachungsregeln.")

# English (reference; German below is what runs):
#   {rules}
#
#   Simplify the following counselling text according to these 16 rules.
#   Important: Do not omit any content. Do not add any new content. Do not change the meaning.
#   Answer ONLY with the simplified text, without explanation.
#
#   Original text:
#   {source}
TEMPLATE = """{rules}

Vereinfache den folgenden Beratungstext nach diesen 16 Regeln.
Wichtig: Lasse keine Inhalte weg. Füge keine neuen Inhalte hinzu. Verändere nicht die Bedeutung.
Antworte NUR mit dem vereinfachten Text, ohne Erklärung.

Originaltext:
{source}"""


def max_sentence_repeat(text: str) -> int:
    """Hoechste Anzahl identischer Saetze — Detektor fuer Greedy-Schleifen."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    return max(collections.Counter(sents).values()) if sents else 0


def chat(server: str, messages: list, max_tokens: int,
         dry_multiplier: float = 0.0, timeout: int = 1800) -> tuple[str, dict]:
    body = {
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "timings_per_token": False,
    }
    if dry_multiplier > 0:
        body["dry_multiplier"] = dry_multiplier
    req = urllib.request.Request(
        f"{server}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.load(r)
    dt = time.time() - t0
    text = resp["choices"][0]["message"]["content"].strip()
    usage = resp.get("usage", {})
    stats = {"wall_s": round(dt, 1),
             "completion_tokens": usage.get("completion_tokens"),
             "prompt_tokens": usage.get("prompt_tokens")}
    return text, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8090")
    ap.add_argument("--texts", required=True, help="JSONL mit {id, content}")
    ap.add_argument("--rules", default="prompts/simplification_simple.md")
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--dry-multiplier", type=float, default=0.8,
                    help="DRY-Staerke fuer die Re-Dekodierung degenerierter "
                         "Items; 0 deaktiviert den Fallback")
    ap.add_argument("--degen-threshold", type=int, default=3,
                    help="Satz >= N-mal identisch gilt als Schleife")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    rules = Path(args.rules).read_text()
    texts = [json.loads(l) for l in open(args.texts)]
    if args.limit:
        texts = texts[: args.limit]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.load(open(out_path)) if out_path.exists() else {}

    n_fallback = 0
    total_tok = total_s = 0.0
    for t in texts:
        tid = str(t["id"])
        if tid in results:
            continue
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": TEMPLATE.format(rules=rules, source=t["content"])},
        ]
        text, stats = chat(args.server, messages, args.max_new_tokens)
        cot_leak = "</think>" in text
        if cot_leak:
            text = re.sub(r"(?s)^.*?</think>\s*", "", text).strip()
        used_fallback = False
        if (args.dry_multiplier > 0
                and max_sentence_repeat(text) >= args.degen_threshold):
            text, stats = chat(args.server, messages, args.max_new_tokens,
                               dry_multiplier=args.dry_multiplier)
            if "</think>" in text:
                cot_leak = True
                text = re.sub(r"(?s)^.*?</think>\s*", "", text).strip()
            used_fallback = True
            n_fallback += 1

        if stats["completion_tokens"]:
            total_tok += stats["completion_tokens"]
            total_s += stats["wall_s"]
        results[tid] = {"final": text, "first_draft": text, "rounds": 0,
                        "converged": True, "trajectory": [],
                        "degen_fallback": used_fallback, "cot_leak": cot_leak,
                        "quant": "Q4_K_M", "gen_stats": stats}
        json.dump(results, open(out_path, "w"), ensure_ascii=False, indent=1)
        flag = " [FALLBACK]" if used_fallback else ""
        tps = (stats["completion_tokens"] or 0) / max(stats["wall_s"], 0.1)
        print(f"[{len(results)}/{len(texts)}] {tid}{flag}  "
              f"{stats['completion_tokens']} tok, {stats['wall_s']}s ({tps:.1f} tok/s)",
              flush=True)

    if total_s:
        print(f"[STATS] Ø Decode-Durchsatz: {total_tok/total_s:.1f} tok/s "
              f"(inkl. Prefill-Anteil in wall_s)")
    print(f"[DONE] → {out_path}  (Fallback bei {n_fallback} Items)")


if __name__ == "__main__":
    main()
