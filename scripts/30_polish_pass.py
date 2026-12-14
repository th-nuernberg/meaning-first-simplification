#!/usr/bin/env python
"""Edge-Glättungs-Experiment: zweiter Call ans selbe 3B-Basismodell
(Adapter AUS = Basis-Instruct als Grammatik-Korrektor).

Motivation: Ministral-3B-Student erreicht Inhalts-Parität mit dem
128B-Lehrer, verliert aber die Form-Stufe (Grammatikbrüche wie „deine
Schulstoff"). Hypothese: ein minimaler Korrektur-Pass mit denselben
Gewichten (LoRA aus) schließt die Lücke — on-device ohne Zusatzspeicher.

Der Prompt ist bewusst chirurgisch: NUR Sprachfehler, kein Inhalt,
kein Registerwechsel (kurze Sätze bleiben kurz).

  python scripts/30_polish_pass.py \
      --model mistralai/Ministral-3-3B-Instruct-2512-BF16 \
      --input outputs/refine/loop_eval_student-dpo-medium_ministral3-3b.json \
      --output outputs/refine/loop_eval_student-polished_ministral3-3b.json \
      --limit 10
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

# English (reference; German below is what runs):
#   You are a proofreader for Easy Language (plain German) texts. You correct
#   only linguistic errors and change nothing else.
SYSTEM = ("Du bist Korrektor für Texte in Einfacher Sprache. Du korrigierst "
          "ausschließlich sprachliche Fehler und änderst sonst nichts.")

# English (reference; German below is what runs):
#   In this Easy Language text, correct ONLY linguistic errors:
#   - grammatical errors (e.g. wrong articles, wrong endings, wrong case)
#   - wrong word forms and typos
#   - incomplete sentences
#
#   Rules:
#   1. Change NOTHING about the content. Do not add any information, do not omit any.
#   2. NEVER change numbers, names, or the contents of quotation marks.
#   3. Keep the Easy Language style: short sentences stay short, simple words
#      stay simple. Do NOT replace "von" ("of") constructions with the genitive
#      (correct stays: "der Tod von einer Person" / "the death of a person").
#   4. The text's form of address stays EXACTLY the same: if the text uses the
#      informal "du" ("du", "dich", "dein"), it stays informal. If it uses the
#      formal "Sie" ("Sie", "Ihnen", "Ihr"), it stays formal — capitalized.
#      NEVER swap or mix "du" and "Sie".
#   5. Use NO markdown characters (no *, **, _, #).
#   6. Sentences without errors you copy VERBATIM. Paragraphs and order stay
#      exactly the same.
#
#   Answer ONLY with the corrected text, without explanation.
#
#   Text:
#   {draft}
TEMPLATE = """Korrigiere in diesem Text in Einfacher Sprache AUSSCHLIESSLICH sprachliche Fehler:
- Grammatikfehler (z. B. falsche Artikel, falsche Endungen, falscher Kasus)
- falsche Wortformen und Tippfehler
- unvollständige Sätze

Regeln:
1. Ändere NICHTS am Inhalt. Keine Information hinzufügen, keine weglassen.
2. Ändere NIEMALS Zahlen, Namen oder Anführungszeichen-Inhalte.
3. Behalte den Stil der Einfachen Sprache bei: kurze Sätze bleiben kurz,
   einfache Wörter bleiben einfach. „von"-Konstruktionen NICHT durch
   Genitiv ersetzen (richtig bleibt: „der Tod von einer Person").
4. Die Anredeform des Textes bleibt EXAKT erhalten: Duzt der Text („du",
   „dich", „dein"), bleibt es beim Du. Siezt er („Sie", „Ihnen", „Ihr"),
   bleibt es beim Sie — großgeschrieben. NIEMALS du und Sie tauschen
   oder mischen.
5. Verwende KEINE Markdown-Zeichen (kein *, **, _, #).
6. Sätze ohne Fehler übernimmst du WÖRTLICH. Absätze und Reihenfolge
   bleiben exakt gleich.

Antworte NUR mit dem korrigierten Text, ohne Erklärung.

Text:
{draft}"""


_NUM_RE = __import__("re").compile(r"\d+")


def guard(draft: str, polished: str) -> tuple[str, str]:
    """Deterministische Edge-Guards: (Text, Grund). Fällt bei Verstößen
    absatzweise oder ganz auf den Entwurf zurück."""
    import re
    polished = re.sub(r"\*+", "", polished).replace("_", " ").strip()
    if _NUM_RE.findall(polished) != _NUM_RE.findall(draft):
        return draft, "zahlen_geaendert"

    # Anrede-Guard: du<->Sie-Konversion oder -Mischung ist keine Korrektur.
    def _du(t):
        return len(re.findall(r"\b(du|dich|dir|dein\w*)\b", t))
    def _sie(t):
        return len(re.findall(r"(?<![.!?:]\s)(?<!^)\b(Sie|Ihnen|Ihr\w*)\b", t))
    d_du, p_du = _du(draft), _du(polished)
    d_sie, p_sie = _sie(draft), _sie(polished)
    if d_du >= 2 and p_du < 0.7 * d_du:
        return draft, "anrede_du_verloren"
    if d_sie >= 2 and p_sie < 0.7 * d_sie and p_du > d_du:
        return draft, "anrede_sie_verloren"
    if not 0.85 <= len(polished) / max(len(draft), 1) <= 1.2:
        return draft, "laenge"
    dp, pp = draft.split("\n\n"), polished.split("\n\n")
    if len(dp) != len(pp):
        return polished, "ok_absatzzahl_abweichend"
    out = []
    fell_back = False
    for d, p in zip(dp, pp):
        dw, pw = d.split(), p.split()
        common = len(set(dw) & set(pw))
        if common < 0.6 * max(len(dw), 1):        # Absatz zu stark umgebaut
            out.append(d)
            fell_back = True
        else:
            out.append(p)
    return "\n\n".join(out), ("absatz_fallback" if fell_back else "ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/Ministral-3-3B-Instruct-2512-BF16")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer
    load_base_model = __import__("12_train_sft").load_base_model
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model, _ = load_base_model(args.model, bnb=None)
    model.eval()

    src = json.load(open(args.input))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.load(open(out_path)) if out_path.exists() else {}

    items = sorted(src)[: args.limit] if args.limit else sorted(src)
    for tid in items:
        if tid in results:
            continue
        draft = src[tid]["final"]
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": TEMPLATE.format(draft=draft)},
        ]
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_dict=True,
            return_tensors="pt", enable_thinking=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                 do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id
                                 or tokenizer.eos_token_id)
        text = tokenizer.decode(gen[0][inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True).strip()
        text, guard_reason = guard(draft, text)
        results[tid] = {"final": text, "first_draft": draft, "rounds": 1,
                        "converged": True, "trajectory": [],
                        "polish_changed": text.strip() != draft.strip(),
                        "guard": guard_reason}
        json.dump(results, open(out_path, "w"), ensure_ascii=False, indent=1)
        print(f"[{len(results)}/{len(items)}] {tid}"
              f"{' [GEÄNDERT]' if results[tid]['polish_changed'] else ' [identisch]'}")

    print(f"[DONE] → {out_path}")


if __name__ == "__main__":
    main()
