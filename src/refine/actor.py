"""Aktor: erzeugt Erstentwurf und gezielte Revisionen.

Default: Mistral-Small-3.2 (produktionsrealistisch — läuft in der Produktions-App im
Dauerbetrieb). Erstentwurf nutzt denselben 16-Regeln-Prompt wie die
Produktions-Pipeline (prompts/simplification_simple.md).

Paper reference: Diagnose (steps 4-5), the actor in "The critic-refine loop";
Supplementary "Decoding parameters".
"""
from __future__ import annotations

from pathlib import Path

from src.llm_client import chat

DEFAULT_ACTOR = "mistralai/Mistral-Small-3.2-24B-Instruct-2506"
_PROMPT_FILE = Path(__file__).parent.parent.parent / "prompts" / "simplification_simple.md"

# English (reference; German below is what runs):
#   You are an expert in Easy Language (plain German) and simplify psychosocial
#   counselling texts according to the 16 simplification rules.
GENERATE_SYSTEM = (
    "Du bist Experte für Einfache Sprache und vereinfachst psychosoziale "
    "Beratungstexte nach den 16 Vereinfachungsregeln."
)

# English (reference; German below is what runs):
#   {rules}   ({rules} and {source} are placeholders.)
#
#   Simplify the following counselling text according to these 16 rules.
#   Important: Do not omit any content. Do not add new content. Do not change
#   the meaning.
#   Answer ONLY with the simplified text, without explanation.
#
#   Original text:
#   {source}
GENERATE_TEMPLATE = """{rules}

Vereinfache den folgenden Beratungstext nach diesen 16 Regeln.
Wichtig: Lasse keine Inhalte weg. Füge keine neuen Inhalte hinzu. Verändere nicht die Bedeutung.
Antworte NUR mit dem vereinfachten Text, ohne Erklärung.

Originaltext:
{source}"""

# English (reference; German below is what runs):
#   {rules}   ({rules}, {source}, {draft} and {feedback} are placeholders.)
#
#   You have already simplified this counselling text, but the check found
#   problems.
#
#   Original text:
#   {source}
#
#   Your previous simplification:
#   {draft}
#
#   Problems found:
#   {feedback}
#
#   Revise the simplification and fix these problems in a TARGETED way. Keep
#   everything that is already good. Do not omit any content, do not add
#   anything.
#   Answer ONLY with the revised text, without explanation.
REVISE_TEMPLATE = """{rules}

Du hast diesen Beratungstext bereits vereinfacht, aber die Prüfung hat Probleme gefunden.

Originaltext:
{source}

Deine bisherige Vereinfachung:
{draft}

Gefundene Probleme:
{feedback}

Überarbeite die Vereinfachung und behebe GEZIELT diese Probleme. Behalte alles bei,
was bereits gut ist. Lasse keine Inhalte weg, füge nichts hinzu.
Antworte NUR mit dem überarbeiteten Text, ohne Erklärung."""

# Minimal-Edit-Variante: der Standard-Revise schreibt den Text faktisch neu
# und verliert dabei regelmaessig, was vorher richtig war (beobachtet als
# oszillierende Befundzahlen ueber Runden). Hier: chirurgische Aenderung,
# alles Unbeanstandete bleibt WOERTLICH stehen.
# English (reference; German below is what runs):
#   {rules}   ({rules}, {source}, {draft} and {feedback} are placeholders.)
#
#   You have already simplified this counselling text. A check found a short
#   list of concrete problems. Your task is a MINIMAL correction — not a
#   rewrite.
#
#   Original text:
#   {source}
#
#   Your previous simplification:
#   {draft}
#
#   Problems to fix (ONLY these):
#   {feedback}
#
#   Rules for the correction:
#   1. Change EXCLUSIVELY the spots that concern the problems.
#   2. Every other sentence you carry over VERBATIM and in the same order.
#   3. If a core message is missing: insert it at the contextually fitting
#      place (do not append it at the end) — with content from the original
#      text, invent nothing.
#   4. If a sentence is marked as possibly fabricated: remove or correct
#      exactly that sentence.
#   5. No new repetitions: do not say anything twice that is already in the
#      text.
#   Answer ONLY with the corrected text, without explanation.
REVISE_MINIMAL_TEMPLATE = """{rules}

Du hast diesen Beratungstext bereits vereinfacht. Eine Prüfung hat eine
kleine Liste konkreter Probleme gefunden. Deine Aufgabe ist eine
MINIMALE Korrektur — kein Neuschreiben.

Originaltext:
{source}

Deine bisherige Vereinfachung:
{draft}

Zu behebende Probleme (NUR diese):
{feedback}

Regeln für die Korrektur:
1. Ändere AUSSCHLIESSLICH die Stellen, die die Probleme betreffen.
2. Jeden anderen Satz übernimmst du WÖRTLICH und in derselben Reihenfolge.
3. Fehlt eine Kernbotschaft: füge sie an der inhaltlich passenden Stelle ein
   (nicht am Ende anhängen) — mit Inhalten aus dem Originaltext, nichts erfinden.
4. Ist ein Satz als möglicherweise hinzuerfunden markiert: entferne oder
   korrigiere genau diesen Satz.
5. Keine neuen Wiederholungen: sag nichts doppelt, was im Text schon steht.
Antworte NUR mit dem korrigierten Text, ohne Erklärung."""


def _rules() -> str:
    return _PROMPT_FILE.read_text()


def generate(source: str, model: str = DEFAULT_ACTOR, temperature: float = 0.3) -> str | None:
    return chat(model, GENERATE_SYSTEM,
                GENERATE_TEMPLATE.format(rules=_rules(), source=source),
                max_tokens=1024, temperature=temperature)


def revise(source: str, draft: str, feedback: list[str],
           model: str = DEFAULT_ACTOR, temperature: float = 0.3,
           minimal_edit: bool = False) -> str | None:
    fb = "\n".join(f"- {f}" for f in feedback)
    template = REVISE_MINIMAL_TEMPLATE if minimal_edit else REVISE_TEMPLATE
    return chat(model, GENERATE_SYSTEM,
                template.format(rules=_rules(), source=source,
                                draft=draft, feedback=fb),
                max_tokens=1024, temperature=temperature)
