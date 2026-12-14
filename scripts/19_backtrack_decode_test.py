#!/usr/bin/env python
"""Machbarkeitstest: Lexikon-verifiziertes Backtracking-Decoding (Qwen-Student).

Idee (analog Speculative Decoding, aber mit deterministischem Verifier):
Das Modell generiert frei; sobald ein Wort vollständig ist, prüft ein
Lexikon-Check (Zipf + Deflektion + Kompositazerlegung + Allowlist), ob das
Wort für Einfache Sprache akzeptabel ist. Wenn nicht: KV-Cache auf den
Wortanfang zurückschneiden, erstes Token des abgelehnten Worts an dieser
Position sperren, neu dekodieren (greedy → deterministisch). Nach
--retry-budget Fehlversuchen pro Position wird der beste abgelehnte
Kandidat erzwungen (kein Livelock).

Bedingungen (gleiches Modell, gleicher Prompt, greedy):
  baseline  : normales Decoding ohne Intervention
  backtrack : mit Wort-Check + Rollback

Beispiel:
  poetry run python scripts/19_backtrack_decode_test.py --limit 12
  poetry run python scripts/19_backtrack_decode_test.py --model Qwen/Qwen3-4B-Instruct-2507 --adapter <pfad>  # Cluster
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from src.metrics.lexical import is_acceptable, lexical_score, word_zipf
from src.metrics.meaning import score_semantic_similarity
from src.metrics.simplicity import score_simplicity

BASE = Path(__file__).parent.parent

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

# Domänenbegriffe, die trotz niedriger Zipf-Frequenz bleiben dürfen
DEFAULT_ALLOWLIST = {
    "depression", "depressionen", "therapie", "therapeut", "therapeutin",
    "psychotherapie", "angststörung", "medikament", "medikamente",
    "impfung", "impfstoff", "impfstoffe", "beratung", "beraterin",
}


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


class BacktrackDecoder:
    def __init__(self, model, tokenizer, allowlist: set[str],
                 zipf_threshold: float, retry_budget: int, max_rollbacks: int):
        self.model = model
        self.tok = tokenizer
        self.allowlist = allowlist
        self.zipf_threshold = zipf_threshold
        self.retry_budget = retry_budget
        self.max_rollbacks = max_rollbacks
        self.eos_ids = {tokenizer.eos_token_id}
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if im_end is not None:
            self.eos_ids.add(im_end)

    def _forward(self, ids: list[int], cache) -> torch.Tensor:
        """Forward eines Token-Chunks, gibt Logits des letzten Tokens zurück."""
        x = torch.tensor([ids], device=self.model.device)
        with torch.no_grad():
            out = self.model(input_ids=x, past_key_values=cache, use_cache=True)
        return out.logits[0, -1]

    def _piece(self, tid: int) -> tuple[str, bool, bool]:
        """(dekodierter Text, beginnt neues Segment, enthält Buchstaben)"""
        tok_str = self.tok.convert_ids_to_tokens(tid) or ""
        text = self.tok.decode([tid])
        starts_new = tok_str.startswith(("Ġ", "Ċ")) or text.startswith((" ", "\n"))
        return text, starts_new, any(c.isalpha() for c in text)

    def _word_ok(self, word: str) -> bool:
        return is_acceptable(word, self.allowlist, self.zipf_threshold)

    @torch.no_grad()
    def decode(self, messages: list[dict], max_new_tokens: int,
               check: bool) -> dict:
        inputs = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors="pt").to(self.model.device)
        prompt_ids = inputs["input_ids"][0].tolist()
        plen = len(prompt_ids)

        cache = DynamicCache()
        logits = self._forward(prompt_ids, cache)

        generated: list[int] = []       # akzeptierte Token-IDs
        cur_word: list[int] = []        # Token-IDs des laufenden Worts
        word_start = 0                  # Index in generated, an dem cur_word beginnt
        banned: dict[int, set] = defaultdict(set)   # pos -> gesperrte erste Tokens
        rejected: dict[int, list] = defaultdict(list)  # pos -> [(zipf, ids, wort)]
        locked: set[int] = set()        # Positionen mit erzwungenem Wort
        rollbacks, forced, rejections = 0, [], []
        checking = check
        t0 = time.time()

        def rollback_to(pos: int) -> torch.Tensor:
            """Cache auf generated[:pos] kürzen, Logits für pos regenerieren."""
            nonlocal generated
            generated = generated[:pos]
            for p in [p for p in banned if p > pos]:  # stale Bans verworfener Pfade
                del banned[p]
                rejected.pop(p, None)
                locked.discard(p)
            cache.crop(plen + pos - 1 if pos > 0 else plen - 1)
            last = generated[pos - 1] if pos > 0 else prompt_ids[-1]
            return self._forward([last], cache)

        while len(generated) < max_new_tokens:
            pos = len(generated)
            if banned[pos]:
                logits = logits.clone()
                logits[list(banned[pos])] = float("-inf")
            tid = int(torch.argmax(logits))

            is_eos = tid in self.eos_ids
            text, starts_new, has_alpha = ("", True, False) if is_eos else self._piece(tid)

            # Wortgrenze erreicht → laufendes Wort prüfen
            if cur_word and (is_eos or starts_new or not has_alpha):
                word = self.tok.decode(cur_word).strip()
                if (checking and word_start not in locked
                        and not self._word_ok(word)):
                    z = word_zipf(word)
                    rejected[word_start].append((z, list(cur_word), word))
                    banned[word_start].add(cur_word[0])
                    rollbacks += 1
                    rejections.append({"word": word, "zipf": round(z, 2),
                                       "pos": word_start})
                    if rollbacks >= self.max_rollbacks:
                        checking = False  # Terminierung garantieren
                    if len(banned[word_start]) >= self.retry_budget:
                        # bestes abgelehntes Wort erzwingen
                        best_z, best_ids, best_w = max(rejected[word_start])
                        logits = rollback_to(word_start)
                        logits = self._forward(best_ids, cache)
                        generated.extend(best_ids)
                        cur_word = list(best_ids)
                        locked.add(word_start)
                        forced.append(best_w)
                        continue
                    logits = rollback_to(word_start)
                    cur_word = []
                    continue
                cur_word = []

            if is_eos:
                break

            # Token akzeptieren und füttern
            if has_alpha and (starts_new or not cur_word):
                word_start = pos
                cur_word = [tid]
            elif has_alpha:
                cur_word.append(tid)
            generated.append(tid)
            logits = self._forward([tid], cache)

        text = self.tok.decode(generated, skip_special_tokens=True).strip()
        return {
            "text": text,
            "n_tokens": len(generated),
            "rollbacks": rollbacks,
            "rejections": rejections,
            "forced": forced,
            "check_disabled": check and not checking,
            "seconds": round(time.time() - t0, 1),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--adapter", default=None, help="Pfad zum LoRA-Adapter")
    ap.add_argument("--split", choices=["eval", "dev", "train"], default="dev")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--rules", default="prompts/simplification_simple.md")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--zipf-threshold", type=float, default=3.0)
    ap.add_argument("--retry-budget", type=int, default=5)
    ap.add_argument("--max-rollbacks", type=int, default=80)
    ap.add_argument("--allowlist", default=None, help="Datei, ein Wort pro Zeile")
    args = ap.parse_args()

    allowlist = set(DEFAULT_ALLOWLIST)
    if args.allowlist:
        allowlist |= {w.strip().lower() for w in open(args.allowlist) if w.strip()}

    print(f"[INFO] Lade {args.model} ...")
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16).to(device)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        print(f"[INFO] Adapter: {args.adapter}")
    model.eval()

    decoder = BacktrackDecoder(model, tokenizer, allowlist,
                               args.zipf_threshold, args.retry_budget,
                               args.max_rollbacks)
    rules = (BASE / args.rules).read_text()
    texts = load_split_texts(args.split)[: args.limit]
    print(f"[INFO] {len(texts)} Texte ({args.split}), Gerät: {model.device}")

    # Resume: vorhandene Ergebnisse übernehmen, wenn die relevanten Args passen
    out_path = BASE / "outputs" / "backtrack_decode_test.json"
    resume_keys = ("model", "adapter", "max_new_tokens", "zipf_threshold",
                   "retry_budget", "split")
    results = []
    if out_path.exists():
        prev = json.load(open(out_path))
        if all(prev["args"].get(k) == getattr(args, k) for k in resume_keys):
            results = prev["results"]
            print(f"[INFO] Resume: {len(results)} Texte bereits vorhanden")
    done = {r["id"] for r in results}

    for i, t in enumerate(texts, 1):
        if t["id"] in done:
            continue
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": TEMPLATE.format(rules=rules,
                                                        source=t["content"])},
        ]
        row = {"id": t["id"], "source": t["content"]}
        for cond, check in (("baseline", False), ("backtrack", True)):
            r = decoder.decode(messages, args.max_new_tokens, check=check)
            r.update(lexical_score(r["text"]))
            r.update(score_simplicity(r["text"]))
            r.update(score_semantic_similarity(t["content"], r["text"]))
            row[cond] = r
            print(f"[{i}/{len(texts)}] {t['id']} {cond}: "
                  f"{r['n_tokens']} tok, {r['rollbacks']} rollbacks, "
                  f"rare={r['rare_share']:.2f}, sim={r['semantic_similarity']:.2f}, "
                  f"{r['seconds']}s")
        results.append(row)
        with open(out_path, "w") as f:  # Checkpoint nach jedem Text
            json.dump({"args": vars(args), "results": results}, f,
                      ensure_ascii=False, indent=1)

    import statistics as st
    print(f"\nn={len(results)}")
    print(f"{'':12}{'rare_share':>11}{'zipf_mean':>11}{'WSTF':>8}{'sem_sim':>9}{'tok/s':>8}")
    for cond in ("baseline", "backtrack"):
        rs = [r[cond] for r in results]
        tps = sum(x["n_tokens"] for x in rs) / max(sum(x["seconds"] for x in rs), 1e-9)
        print(f"{cond:<12}"
              f"{st.mean(x['rare_share'] for x in rs):>11.3f}"
              f"{st.mean(x['zipf_mean_content'] for x in rs):>11.3f}"
              f"{st.mean(x['wiener_sachtextformel'] for x in rs):>8.2f}"
              f"{st.mean(x['semantic_similarity'] for x in rs):>9.3f}"
              f"{tps:>8.1f}")
    n_rej = sum(len(r["backtrack"]["rejections"]) for r in results)
    n_forced = sum(len(r["backtrack"]["forced"]) for r in results)
    n_disabled = sum(1 for r in results if r["backtrack"]["check_disabled"])
    print(f"\nRollbacks gesamt: {n_rej}, erzwungen (Budget erschöpft): {n_forced}, "
          f"Check deaktiviert (max-rollbacks): {n_disabled}/{len(results)} Texte")
    print(f"Details: {out_path}")


if __name__ == "__main__":
    main()
