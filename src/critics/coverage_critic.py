"""Ebene 4: Coverage-Kritiker — sind die Kernbotschaften des Originals noch da?

Umkehrrichtung zum Faithfulness-Gate: Das Gate prueft nur, ob das VERBLIEBENE
wahr ist (Original ⊨ vereinfachter Satz) — Auslassungen erzeugen
konstruktionsbedingt keinen Befund. Beispiel EVAL-190049: 5 von 6
Kernaussagen verloren, Gate-Score 0.73, null Befunde, Loop konvergiert.

Design (kostenbewusst):
  1. Kernbotschaften werden EINMAL pro Quelltext per LLM extrahiert und
     gecacht — als schlichte Aussagesaetze in der Stimme des Textes, ohne
     Meta-Rahmen ("Der Text empfiehlt ..." scheitert als NLI-Hypothese;
     Lektion aus Script 20, halbierte dort den Dissens).
  2. Die Pruefung pro Runde laeuft lokal per NLI: Praemisse = Draft,
     Hypothese = Kernbotschaft. Kein API-Call pro Runde.

Zielkonflikt-Schutz: maximal MAX_MESSAGES Botschaften (das LLM priorisiert
Warnungen, Handlungsempfehlungen, zentrale Informationen) — der Kritiker
erzwingt Kernerhalt, keine Vollstaendigkeit jedes Details, sonst kaempft er
gegen die Vereinfachungs-Kritiker.

Paper reference: Diagnose (steps 4-5), section "The meaning-first protocol
(judge v2)".
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from pathlib import Path

from src.llm_client import chat

# Bewusst NICHT der Duell-Judge (GPT-OSS-120B) und nicht die Aktor-Familie
# (Mistral): Kritiker, die Judge-Urteile in den Text hineinrevidieren, wuerden
# direkt auf den Geschmack des Richters optimieren (Goodhart 2. Ordnung).
# Llama-3.3-70B ist die dritte Familie; sein Positions-Bias betrifft nur
# Paarvergleiche, die hier nicht vorkommen.
COVERAGE_MODEL = "meta-llama/Llama-3.3-70B-Instruct"
MAX_MESSAGES = 6
DEFAULT_THRESHOLD = 0.5

_CACHE_FILE = (Path(__file__).parent.parent.parent
               / "outputs" / "coverage_extraction_cache.json")
_lock = threading.Lock()
_nli_lock = threading.Lock()

# English (reference; German below is what runs):
#   You are a psychosocial counselling professional and distil the core
#   messages of a counselling text. You invent nothing.
SYSTEM = ("Du bist Fachkraft für psychosoziale Beratung und destillierst die "
          "Kernbotschaften eines Beratungstextes. Du erfindest nichts.")

# English (reference; German below is what runs):
#   Extract the core messages of the following counselling text — the
#   statements whose loss during simplification would harm the help-seeking
#   person or gut the answer. Prioritise in this order:
#   1. Warnings and safety notices
#   2. Concrete recommendations for action (with the how/when)
#   3. The emotional core message to the person — validation, relief,
#      encouragement (e.g. "You have already made some amends", "Your feelings
#      are understandable"). Counselling replies often work precisely through
#      this sentence.
#   4. Central factual information
#   At most {max_n}.  ({max_n} and {source} are placeholders.)
#
#   Text:
#   {source}
#
#   Return ONLY a JSON object:
#   {{"messages": ["...", "..."]}}   ({{...}} is a literal brace in the output.)
#
#   Rules for each message:
#   - Phrase it in EASY LANGUAGE (plain German): short sentences, simple words,
#     no foreign/technical terms — the way it could appear in a simplified
#     version. (The message is checked against a simplified text; complex
#     wording produces false alarms.)
#   - CONDITIONS AND LIMITATIONS are part of the message: if something holds
#     only under a precondition, with a specific method, or as a possibility
#     ("can"), that must appear in the message.
#     Wrong: "The treatment lasts 17 weeks."
#     Right: "With a particular treatment method it can take only 17 weeks."
#   - A plain declarative sentence in the voice of the text, as it would stand
#     before a help-seeking person.
#   - NO meta-framing: not "The text recommends ...", not "It is pointed out
#     ...". Wrong: "A hotline is mentioned." Right: "In an emergency you can
#     call the hotline."
#   - Only what is in the text, no additions.
#   - Incidental courtesies and filler phrases are not core messages.
TEMPLATE = """Extrahiere die Kernbotschaften des folgenden Beratungstextes — die Aussagen,
deren Verlust beim Vereinfachen der ratsuchenden Person schaden oder die
Antwort entkernen würde. Priorisiere in dieser Reihenfolge:
1. Warnungen und Sicherheitshinweise
2. Konkrete Handlungsempfehlungen (mit dem Wie/Wann)
3. Die emotionale Kernbotschaft an die Person — Validierung, Entlastung,
   Zuspruch (z. B. "Du hast bereits etwas wiedergutgemacht", "Ihre Gefühle
   sind verständlich"). Beratungsantworten wirken oft genau über diesen Satz.
4. Zentrale Sachinformationen
Maximal {max_n}.

Text:
{source}

Gib NUR ein JSON-Objekt zurück:
{{"messages": ["...", "..."]}}

Regeln für jede Botschaft:
- Formuliere sie in EINFACHER SPRACHE: kurze Sätze, einfache Wörter, keine
  Fremdwörter — so, wie sie in einer vereinfachten Fassung stehen könnte.
  (Die Botschaft wird gegen einen vereinfachten Text geprüft; komplexe
  Formulierungen erzeugen falsche Fehlalarme.)
- BEDINGUNGEN UND EINSCHRÄNKUNGEN gehören zur Botschaft: Gilt etwas nur
  unter einer Voraussetzung, mit einer bestimmten Methode oder als
  Möglichkeit ("kann"), muss das in der Botschaft stehen.
  Falsch: "Die Behandlung dauert 17 Wochen."
  Richtig: "Mit einer bestimmten Behandlungsmethode kann es nur 17 Wochen dauern."
- Ein schlichter Aussagesatz in der Stimme des Textes, wie er einer
  ratsuchenden Person gegenüber dastünde.
- KEIN Meta-Rahmen: nicht "Der Text empfiehlt ...", nicht "Es wird darauf
  hingewiesen ...". Falsch: "Es wird eine Hotline genannt." Richtig:
  "Im Notfall können Sie die Hotline anrufen."
- Nur was im Text steht, keine Ergänzungen.
- Nebensächliche Höflichkeiten und Floskeln sind keine Kernbotschaften."""

# English (reference; German below is what runs):
#   Simplified text:
#   {draft}   ({draft} and {numbered} are placeholders.)
#
#   For each of the following messages, check strictly whether it is preserved
#   in the simplified text:
#
#   - "enthalten" (contained): The concrete recommendation/warning/information
#     is recognisable — other, simpler words are fine. BUT: "contained"
#     requires that the how (method, technique), the when (condition,
#     precondition) and limitations ("can", "only if") of the message are also
#     recognisable.
#   - "abgeschwächt" (weakened): Only a generalised, gutted version remains.
#     Example 1: message "Practise techniques that improve your memory." — the
#     text only says "Remember things better." (the goal without the how).
#     Example 2: message "Stay calm when you are under pressure." — the text
#     only says "Stay calm." (the condition is missing).
#     Example 3: message "With a particular method it can take only 17 weeks."
#     — the text says "It takes 17 weeks." (possibility became fact, method
#     missing).
#   - "fehlt" (missing): The message can no longer be found.
#
#   Be strict: "contained" is the exception, not the norm. When in doubt choose
#   "weakened".
#
#   {numbered}
#
#   Return ONLY a JSON object:
#   {{"verdicts": ["enthalten" | "abgeschwächt" | "fehlt", ...]}}
#   Exactly one verdict per message, in the same order.
CONFIRM_TEMPLATE = """Vereinfachter Text:
{draft}

Prüfe für jede der folgenden Botschaften streng, ob sie in dem vereinfachten
Text erhalten ist:

- "enthalten": Die konkrete Empfehlung/Warnung/Information ist erkennbar —
  andere, einfachere Wörter sind in Ordnung. ABER: "enthalten" setzt voraus,
  dass auch das Wie (Methode, Technik), das Wann (Bedingung, Voraussetzung)
  und Einschränkungen ("kann", "nur wenn") der Botschaft erkennbar sind.
- "abgeschwächt": Nur noch eine verallgemeinerte, entkernte Fassung ist da.
  Beispiel 1: Botschaft "Übe Techniken, die dein Gedächtnis verbessern." —
  im Text steht nur "Merke dir Dinge besser." (das Ziel ohne das Wie).
  Beispiel 2: Botschaft "Bleib ruhig, wenn du unter Druck stehst." —
  im Text steht nur "Bleib ruhig." (die Bedingung fehlt).
  Beispiel 3: Botschaft "Mit einer bestimmten Methode kann es nur 17 Wochen
  dauern." — im Text steht "Es dauert 17 Wochen." (Möglichkeit wurde zur
  Tatsache, Methode fehlt).
- "fehlt": Die Botschaft ist nicht mehr auffindbar.

Sei streng: "enthalten" ist die Ausnahme, nicht der Normalfall. Im Zweifel
wähle "abgeschwächt".

{numbered}

Gib NUR ein JSON-Objekt zurück:
{{"verdicts": ["enthalten" | "abgeschwächt" | "fehlt", ...]}}
Genau ein Urteil pro Botschaft, in derselben Reihenfolge."""


def _parse_json(raw: str) -> dict | None:
    if not raw:
        return None
    s = raw.strip()
    if s.startswith("```"):
        s = s.split("```")[1]
        s = s[4:] if s.lower().startswith("json") else s
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(s[i:j + 1])
    except json.JSONDecodeError:
        return None


_CACHE_VERSION = "v5"  # v5: Extraktion durch Llama-3.3-70B (Judge-Entkopplung)


def _cache_key(source: str, model: str = "") -> str:
    # Modell gehoert in den Key: sonst vergiftet ein Modellwechsel (oder ein
    # kaputter Lauf eines Modells) die Extraktion aller anderen.
    return (_CACHE_VERSION + ":" + (model.split("/")[-1] if model else "") + ":"
            + hashlib.sha1(source.encode("utf-8")).hexdigest()[:16])


def _load_cache() -> dict:
    if _CACHE_FILE.exists():
        try:
            return json.load(open(_CACHE_FILE))
        except json.JSONDecodeError:
            return {}
    return {}


def extract(source: str, model: str = COVERAGE_MODEL) -> list[str]:
    """Kernbotschaften eines Quelltexts (gecacht, 1 LLM-Call pro Text)."""
    key = _cache_key(source, model)
    with _lock:
        cache = _load_cache()
        if key in cache:
            return cache[key]

    raw = chat(model, SYSTEM, TEMPLATE.format(source=source, max_n=MAX_MESSAGES),
               max_tokens=1024, temperature=0.0)
    parsed = _parse_json(raw or "")
    messages = []
    if parsed and isinstance(parsed.get("messages"), list):
        messages = [str(m).strip() for m in parsed["messages"] if str(m).strip()]
        messages = messages[:MAX_MESSAGES]
    messages = _make_satisfiable(messages, model)

    with _lock:
        cache = _load_cache()
        cache[key] = messages
        _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        json.dump(cache, open(_CACHE_FILE, "w"), ensure_ascii=False, indent=1)
    return messages


# English (reference; German below is what runs):
#   These core messages still contain difficult or rare words (marked).
#   Rephrase EACH message in Easy Language — short sentences, only common
#   everyday words. Paraphrase technical terms instead of naming them. The
#   meaning must be preserved exactly.
#
#   {numbered}   ({numbered} is a placeholder.)
#
#   Return ONLY a JSON object:
#   {{"messages": ["...", "..."]}}
#   Exactly one message per input, in the same order.
_REPHRASE_TEMPLATE = """Diese Kernbotschaften enthalten noch schwierige oder seltene Wörter
(markiert). Formuliere JEDE Botschaft neu in Einfacher Sprache — kurze Sätze,
nur häufige Alltagswörter. Fachbegriffe umschreiben statt nennen. Der Sinn
muss exakt erhalten bleiben.

{numbered}

Gib NUR ein JSON-Objekt zurück:
{{"messages": ["...", "..."]}}
Genau eine Botschaft pro Eingabe, in derselben Reihenfolge."""


def _make_satisfiable(messages: list[str], model: str) -> list[str]:
    """Botschaften mit seltenen Wörtern einmalig umformulieren lassen.

    Fehlermodus aus dem EVAL-Smoke-Test (Item 182149): die Extraktion setzt
    Jargon als Soll ("Protokoll für dysfunktionale Gedanken") — der Aktor kann
    das in Einfacher Sprache nie erfüllen, der Befund bleibt dauerhaft rot und
    verbrennt Runden. Eine Botschaft, die der Lexik-Kritiker im Draft
    beanstanden würde, darf auch nicht das Soll sein.
    """
    from src.critics.lexical_critic import critique as lex_critique

    bad = {i: lex_critique(m)["rare_words"] for i, m in enumerate(messages)}
    bad = {i: w for i, w in bad.items() if w}
    if not bad:
        return messages
    numbered = "\n".join(
        f"{n+1}. {messages[i]}  [schwierig: {', '.join(bad[i][:3])}]"
        for n, i in enumerate(sorted(bad)))
    raw = chat(model, SYSTEM, _REPHRASE_TEMPLATE.format(numbered=numbered),
               max_tokens=1024, temperature=0.0)
    parsed = _parse_json(raw or "")
    if parsed and isinstance(parsed.get("messages"), list) \
            and len(parsed["messages"]) == len(bad):
        for n, i in enumerate(sorted(bad)):
            new = str(parsed["messages"][n]).strip()
            if new:
                messages[i] = new
    return messages


def _entailment(premise: str, hypothesis: str) -> float:
    import torch
    from src.metrics.faithfulness import (_get_nli_model, _get_entailment_label,
                                          NLI_LOCK)

    model, tok, id2label = _get_nli_model()
    with NLI_LOCK:
        inputs = tok(premise, hypothesis, return_tensors="pt",
                     truncation=True, max_length=512)
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits[0], dim=-1)
        ent = _get_entailment_label(id2label)
        idx = [i for i, lab in id2label.items() if lab == ent][0]
        return float(probs[idx])


def _confirm(draft: str, candidates: list[str], model: str) -> list[str]:
    """Ein gebuendelter LLM-Call fuer alle NLI-Verdachtsfaelle.

    NLI produziert bei lexikalisch stark abweichenden Paraphrasen falsche
    Fehlalarme (Register-Mismatch komplex/einfach); ein binaeres LLM-Urteil
    ist dagegen zu grosszuegig (winkt entkernte Fassungen durch). Daher das
    Dreistufen-Urteil aus der Auslassungsanalyse (Script 21). Bei
    Parse-Fehlern gilt konservativ "enthalten" (lieber eine Auslassung
    uebersehen als den Loop mit Fehlalarmen in Endlos-Revisionen treiben).
    """
    numbered = "\n".join(f"{i+1}. {m}" for i, m in enumerate(candidates))
    raw = chat(model, SYSTEM,
               CONFIRM_TEMPLATE.format(draft=draft, numbered=numbered),
               max_tokens=1024, temperature=0.0)
    parsed = _parse_json(raw or "")
    if not parsed or not isinstance(parsed.get("verdicts"), list) \
            or len(parsed["verdicts"]) != len(candidates):
        return ["enthalten"] * len(candidates)
    out = []
    for v in parsed["verdicts"]:
        v = str(v).strip().lower()
        if v.startswith("fehlt"):
            out.append("fehlt")
        elif v.startswith("abgeschw"):
            out.append("abgeschwächt")
        else:
            out.append("enthalten")
    return out


def critique(source: str, draft: str,
             threshold: float = DEFAULT_THRESHOLD,
             model: str = COVERAGE_MODEL) -> dict:
    """Prueft jede Kernbotschaft gegen den Draft (Praemisse=Draft)."""
    messages = extract(source, model=model)
    checks = []
    for m in messages:
        p = _entailment(draft, m)
        checks.append({"message": m, "entailment": round(p, 3),
                       "covered": p >= threshold})
    suspects = [i for i, c in enumerate(checks) if not c["covered"]]
    if suspects:
        verdicts = _confirm(draft, [checks[i]["message"] for i in suspects], model)
        for pos, i in enumerate(suspects):
            checks[i]["verdict"] = verdicts[pos]
            if verdicts[pos] == "enthalten":
                checks[i]["covered"] = True   # NLI-Fehlalarm, LLM sieht die Botschaft
                checks[i]["nli_false_alarm"] = True
    for c in checks:
        c.setdefault("verdict", "enthalten" if c["covered"] else "fehlt")

    violations = []
    for c in checks:
        if c["verdict"] == "fehlt":
            violations.append(
                f"Kernbotschaft fehlt: „{c['message']}“ — integriere sie an der "
                f"passenden Stelle in den bestehenden Text (keinen Absatz anhängen, "
                f"nichts wiederholen) und verwende nur Inhalte des Originals.")
        elif c["verdict"] == "abgeschwächt":
            violations.append(
                f"Kernbotschaft nur noch entkernt enthalten: „{c['message']}“ "
                f"— mache sie an ihrer Stelle im Text wieder konkret (das Wie/Wann "
                f"darf nicht verloren gehen); erfinde dabei keine Details, die "
                f"nicht im Original stehen.")
    n_missing = sum(1 for c in checks if c["verdict"] == "fehlt")
    n_weak = sum(1 for c in checks if c["verdict"] == "abgeschwächt")
    covered = len(checks) - n_missing - n_weak
    return {
        "passed": not violations,
        "violations": violations,
        "metrics": {
            "coverage": covered / len(checks) if checks else 1.0,
            "n_messages": len(checks),
            "n_missing": n_missing,
            "n_weak": n_weak,
        },
        "checks": checks,
    }
