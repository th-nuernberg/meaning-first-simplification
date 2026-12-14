"""Ebene 3: Faithfulness-Gate (mDeBERTa-NLI, satzweise).

Goodhart-Schutz: verhindert, dass der Aktor "Löschen statt Vereinfachen"
lernt — Komplexitätsmetriken lassen sich trivial durch Inhaltsverlust optimieren.

Paper reference: Diagnose (steps 4-5), the critic-refine loop;
Supplementary "NLI gate aggregation".
"""
from __future__ import annotations

import json
from pathlib import Path

from src.metrics.faithfulness import score_nli_faithfulness

_THRESHOLD_FILE = Path(__file__).parent.parent.parent / "data" / "critic_thresholds.json"
DEFAULT_MIN_FAITHFULNESS = 0.6


def load_threshold() -> float:
    if _THRESHOLD_FILE.exists():
        return json.load(open(_THRESHOLD_FILE)).get(
            "min_faithfulness", DEFAULT_MIN_FAITHFULNESS)
    return DEFAULT_MIN_FAITHFULNESS


def critique(source: str, draft: str, threshold: float | None = None,
             per_sentence: bool = False) -> dict:
    """per_sentence=True: benennt zusaetzlich die konkreten Verdachtssaetze
    (moegliche Halluzinationen) als Befunde, bestaetigt per LLM.

    Das Aggregat allein ist zu durchlaessig: bei Schwelle 0.43 passieren
    Texte mit erfundenen Details ("Sie hat gelaechelt", EVAL-184587), solange
    genug andere Saetze gedeckt sind. score_nli_faithfulness sammelt die
    flagged_sentences bereits — hier werden sie zu handlungsfaehigem Feedback.
    NLI-Flags allein sind aber Register-Fehlalarme (einfache Paraphrase wird
    nicht als entailed erkannt), daher LLM-Bestaetigung wie beim
    Coverage-Kritiker. Default False, damit bestehende Bedingungen
    (tool-only, hybrid) unveraendert bleiben.
    """
    t = threshold if threshold is not None else load_threshold()
    result = score_nli_faithfulness(source, draft)
    score = result["faithfulness_score"]
    passed = score >= t
    feedback = []
    if not passed:
        feedback.append(
            f"Der vereinfachte Text weicht inhaltlich zu stark vom Original ab "
            f"(Faithfulness {score:.2f}, Ziel ≥ {t:.2f}). Stelle sicher, dass alle "
            f"Kernaussagen des Originals erhalten bleiben — nicht kürzen, sondern vereinfachen."
        )
    confirmed_hallucinations = []
    if per_sentence and result["flagged_sentences"]:
        suspects = sorted(result["flagged_sentences"],
                          key=lambda f: f["entailment_prob"])[:5]
        confirmed_hallucinations = _confirm_hallucinations(
            source, [f["sentence"] for f in suspects], draft=draft)
        for s in confirmed_hallucinations:
            feedback.append(
                f"Möglicherweise hinzuerfunden oder verändert: „{s}“ — "
                f"entferne den Satz oder korrigiere ihn anhand des Originals. "
                f"Erfinde keine Beispiele oder Details, die nicht im Original stehen."
            )
    return {"passed": passed and not confirmed_hallucinations,
            "violations": feedback,
            "metrics": {"faithfulness": score,
                        "n_hallucination_findings": len(confirmed_hallucinations)}}


# English (reference; German below is what runs):
#   You check whether statements in a simplified text are supported by the
#   original. You judge strictly and invent nothing.
_CONFIRM_SYSTEM = ("Du prüfst, ob Aussagen eines vereinfachten Textes durch "
                   "das Original gedeckt sind. Du urteilst streng und erfindest nichts.")

# English (reference; German below is what runs).
# Placeholders {source}, {draft}, {numbered} are filled at runtime; {{ }} are
# literal JSON braces escaped for str.format:
#   Original text:
#   {source}
#
#   Complete simplification (context):
#   {draft}
#
#   For each of the following sentences from the simplification, check whether its
#   content — read IN THE CONTEXT of the complete simplification — is supported in
#   meaning by the original text. Simpler words and rephrasings are fine. Also
#   supported:
#   - Question form: "Who hurt you?" for "having been harmed by important people".
#   - Split conditions: "Fear gets better. When you understand old fears." is the
#     permissible decomposition of "Fear decreases as soon as you understand old
#     fears" — the sentence is supported in context, even if on its own it looks
#     like an unconditional claim.
#   NOT supported is a sentence that contains details, examples, numbers, or claims
#   that the original does not make.
#
#   {numbered}
#
#   Return ONLY a JSON object:
#   {{"verdicts": ["gedeckt" | "nicht gedeckt", ...]}}  ("supported" | "not supported")
#   Exactly one verdict per sentence, in the same order.
_CONFIRM_TEMPLATE = """Originaltext:
{source}

Vollständige Vereinfachung (Kontext):
{draft}

Prüfe für jeden der folgenden Sätze aus der Vereinfachung, ob sein Inhalt —
IM KONTEXT der vollständigen Vereinfachung gelesen — sinngemäß durch den
Originaltext gedeckt ist. Einfachere Wörter und Umformulierungen sind in
Ordnung. Auch gedeckt:
- Frageform: "Wer hat Ihnen weh getan?" für "durch wichtige Menschen
  geschädigt worden zu sein".
- Aufgeteilte Bedingungen: "Angst wird besser. Wenn Sie alte Ängste
  verstehen." ist die zulässige Zerlegung von "Angst nimmt ab, sobald Sie
  alte Ängste verstehen" — der Satz ist im Kontext gedeckt, auch wenn er
  allein wie eine unbedingte Behauptung aussieht.
NICHT gedeckt ist ein Satz, der Details, Beispiele, Zahlen oder Behauptungen
enthält, die das Original nicht macht.

{numbered}

Gib NUR ein JSON-Objekt zurück:
{{"verdicts": ["gedeckt" | "nicht gedeckt", ...]}}
Genau ein Urteil pro Satz, in derselben Reihenfolge."""


# dritte Familie (nicht Judge GPT-OSS, nicht Aktor Mistral) — siehe
# Begruendung in coverage_critic.COVERAGE_MODEL
CONFIRM_MODEL = "meta-llama/Llama-3.3-70B-Instruct"


def _confirm_hallucinations(source: str, sentences: list[str],
                            draft: str = "") -> list[str]:
    import json as _json

    from src.llm_client import chat

    numbered = "\n".join(f"{i+1}. {s}" for i, s in enumerate(sentences))
    raw = chat(CONFIRM_MODEL, _CONFIRM_SYSTEM,
               _CONFIRM_TEMPLATE.format(source=source, draft=draft,
                                        numbered=numbered),
               max_tokens=1024, temperature=0.0)
    if not raw:
        return []
    s = raw.strip()
    if s.startswith("```"):
        s = s.split("```")[1]
        s = s[4:] if s.lower().startswith("json") else s
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return []
    try:
        verdicts = _json.loads(s[i:j + 1]).get("verdicts", [])
    except _json.JSONDecodeError:
        return []
    if len(verdicts) != len(sentences):
        return []
    return [sent for sent, v in zip(sentences, verdicts)
            if str(v).strip().lower().startswith("nicht")]
