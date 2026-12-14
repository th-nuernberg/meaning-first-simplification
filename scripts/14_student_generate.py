#!/usr/bin/env python
"""Inferenz des trainierten Studenten-Modells (Qwen3-4B+Adapter) über einen Split.

Läuft auf dem Cluster (sbatch cluster/student_gen_cluster.sh). Output im selben
Format wie scripts/09_critic_loop.py, damit scripts/10_eval_conditions.py
direkt Duelle fahren kann (Bedingung z.B. "student-dpo").

Degenerations-Fallback: Die fine-getunten Studenten laufen unter reinem Greedy
vereinzelt in Satz-Wiederholungsschleifen (bis 199x derselbe Satz); das
ungetunte Basismodell nicht. Globale Decoder-Eingriffe scheiden aus, beide
wurden empirisch verworfen:
  - repetition_penalty=1.3 bestraft auch die formelle Anrede ("Sie/Ihnen") und
    aendert jeden Text (4B-Duell-Winrate 24% -> 11%).
  - no_repeat_ngram_size global verbietet die in Einfacher Sprache ERWUENSCHTEN
    Parallelstrukturen ("gleiche Woerter fuer gleiche Dinge") und aendert
    ebenfalls jeden Text (4B 24% -> 8%).
Stattdessen Minimalprinzip: pures Greedy wie im Original; nur wenn der Output
nachweislich eine Schleife enthaelt (ein Satz >= 3x identisch), wird GENAU
dieses Item einmal mit no_repeat_ngram_size re-dekodiert. Saubere Outputs
bleiben bit-identisch zum urspruenglichen Verfahren; das Ergebnis vermerkt
pro Item, ob der Fallback griff.
"""
import argparse
import collections
import json
import re
from pathlib import Path

import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
load_base_model = __import__("12_train_sft").load_base_model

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default=None, help="Pfad zum LoRA-Adapter (SFT oder DPO)")
    ap.add_argument("--texts", required=True, help="JSONL mit {id, content}")
    ap.add_argument("--rules", default="prompts/simplification_simple.md")
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--fallback-ngram", type=int, default=4,
                    help="no_repeat_ngram_size fuer die Re-Dekodierung degenerierter "
                         "Items; 0 deaktiviert den Fallback (altes Verhalten)")
    ap.add_argument("--degen-threshold", type=int, default=3,
                    help="Satz >= N-mal identisch gilt als Schleife")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model, _model_type = load_base_model(args.model, bnb=None)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
        print(f"[INFO] Adapter: {args.adapter}")
    model.eval()

    rules = Path(args.rules).read_text()
    texts = [json.loads(l) for l in open(args.texts)]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.load(open(out_path)) if out_path.exists() else {}

    def generate(inputs, ngram: int) -> str:
        gen_kwargs = dict(
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        if ngram > 0:
            gen_kwargs["no_repeat_ngram_size"] = ngram
        with torch.no_grad():
            out = model.generate(**inputs, **gen_kwargs)
        prompt_len = inputs["input_ids"].shape[1]
        return tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True).strip()

    n_fallback = 0
    for t in texts:
        tid = str(t["id"])
        if tid in results:
            continue
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": TEMPLATE.format(rules=rules, source=t["content"])},
        ]
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_dict=True,
            return_tensors="pt",
            enable_thinking=False).to(model.device)

        text = generate(inputs, ngram=0)          # pures Greedy, wie im Original
        # CoT-Leak-Guard: Denkspuren von Hybrid-Reasoning-Modellen (Qwen3.5)
        # abschneiden, falls das Template enable_thinking ignoriert.
        cot_leak = "</think>" in text
        if cot_leak:
            text = re.sub(r"(?s)^.*?</think>\s*", "", text).strip()
        used_fallback = False
        if (args.fallback_ngram > 0
                and max_sentence_repeat(text) >= args.degen_threshold):
            text = generate(inputs, ngram=args.fallback_ngram)
            if "</think>" in text:
                cot_leak = True
                text = re.sub(r"(?s)^.*?</think>\s*", "", text).strip()
            used_fallback = True
            n_fallback += 1

        results[tid] = {"final": text, "first_draft": text, "rounds": 0,
                        "converged": True, "trajectory": [],
                        "degen_fallback": used_fallback, "cot_leak": cot_leak}
        json.dump(results, open(out_path, "w"), ensure_ascii=False, indent=1)
        flag = " [FALLBACK]" if used_fallback else ""
        print(f"[{len(results)}/{len(texts)}] {tid}{flag}")

    print(f"[DONE] → {out_path}  (Fallback bei {n_fallback} Items)")


if __name__ == "__main__":
    main()
