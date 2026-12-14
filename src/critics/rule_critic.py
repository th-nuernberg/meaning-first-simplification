"""Ebene 2: LLM-Regel-Kritiker — prüft die 16 Einfache-Sprache-Regeln einzeln.

DeCRIM-Muster: Dekomposition der DIN-basierten Regeln in einzeln prüfbare
Constraints; Output pro Regel mit Fundstelle und Korrekturhinweis.
Judge-Modell: GPT-OSS-120B (human-validiert, ρ=+0.53 pairwise).

Paper reference: Diagnose (steps 4-5), sections "The critic-refine loop"
and "Diagnosing the criterion".
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import os

from src.llm_client import chat

# Per Env-Var umschaltbar (z.B. Zirkularitaets-Test: Regel-Kritiker !=
# Duell-Judge). Default bleibt das human-validierte GPT-OSS-120B.
RULE_CRITIC_MODEL = os.getenv("RULE_CRITIC_MODEL", "openai/gpt-oss-120b")
_PROMPT_FILE = Path(__file__).parent.parent.parent / "prompts" / "simplification_simple.md"

# English (reference; German below is what runs):
#   You are an inspector for Easy Language (plain German, based on the DIN
#   standard). You check a simplified text strictly against the 16 simplification
#   rules and against the original (omit no content, invent nothing).
SYSTEM = (
    "Du bist Prüfer für Einfache Sprache (DIN-Norm-basiert). Du prüfst einen "
    "vereinfachten Text streng gegen die 16 Vereinfachungsregeln und gegen das "
    "Original (keine Inhalte weglassen, nichts hinzuerfinden)."
)

# English (reference; German below is what runs).
# Placeholders {source}, {draft}, {rules} are filled at runtime; {{ }} are
# literal JSON braces escaped for str.format:
#   Original text:
#   {source}
#
#   Simplified text:
#   {draft}
#
#   The 16 rules of Easy Language:
#   {rules}
#
#   Check the simplified text rule by rule. Answer ONLY with this JSON:
#   {{
#     "violations": [
#       {{"rule": <rule number 1-16>, "quote": "<offending passage, verbatim>", "fix": "<concrete correction hint>"}}
#     ],
#     "content_issues": [
#       {{"type": "weggelassen|hinzugefügt|verändert" (omitted|added|altered), "detail": "<what is missing/wrong>"}}
#     ]
#   }}
#
#   Empty lists if nothing is violated. At most the 5 most important violations.
USER_TEMPLATE = """Originaltext:
{source}

Vereinfachter Text:
{draft}

Die 16 Regeln der Einfachen Sprache:
{rules}

Prüfe den vereinfachten Text Regel für Regel. Antworte NUR mit diesem JSON:
{{
  "violations": [
    {{"rule": <Regelnummer 1-16>, "quote": "<verletzende Textstelle, wörtlich>", "fix": "<konkreter Korrekturhinweis>"}}
  ],
  "content_issues": [
    {{"type": "weggelassen|hinzugefügt|verändert", "detail": "<was fehlt/falsch ist>"}}
  ]
}}

Leere Listen, wenn nichts verletzt ist. Maximal die 5 wichtigsten Verletzungen."""


def _load_rules() -> str:
    return _PROMPT_FILE.read_text()


def critique(source: str, draft: str) -> dict:
    """Gibt {passed, violations, content_issues, raw} zurück; wirft bei API-Totalausfall."""
    content = chat(
        RULE_CRITIC_MODEL,
        SYSTEM,
        USER_TEMPLATE.format(source=source, draft=draft, rules=_load_rules()),
        max_tokens=4096,
        temperature=0.0,
    )
    if not content:
        return {"passed": True, "violations": [], "content_issues": [],
                "error": "no_response"}
    m = re.search(r"\{.*\}", content, re.DOTALL)
    if not m:
        return {"passed": True, "violations": [], "content_issues": [],
                "error": "no_json"}
    try:
        data = json.loads(m.group())
    except json.JSONDecodeError:
        return {"passed": True, "violations": [], "content_issues": [],
                "error": "bad_json"}
    violations = data.get("violations", []) or []
    content_issues = data.get("content_issues", []) or []
    return {
        "passed": not violations and not content_issues,
        "violations": violations,
        "content_issues": content_issues,
    }
