"""Ebene 1b: Lexik-Kritiker — Fachbegriffe und seltene Wörter im Draft.

Problembaustein 1 der Vereinfachung: schwierige Wörter überleben die
Vereinfachung ("kognitiver Verarbeitungsansatz", "Teletherapie"). Die
Lesbarkeits-Tools (WSTF, Satzlänge) sehen das nicht — ein kurzer Satz mit
Fachwort ist "einfach" nach jeder Formel.

Deterministisch und lokal (wordfreq-Zipf über src/metrics/lexical.py, mit
Deflexions- und Komposita-Abmilderung). Feedback nennt die konkreten Wörter,
der Aktor kann ersetzen ODER in einfachen Worten erklären — Einfache Sprache
verbietet Fachwörter nicht, sie verlangt Erklärung.

URLs/E-Mails sind ausgenommen (Lektion aus dem Backtracking-Decoder, der
www-Adressen "vereinfachen" wollte).

Paper reference: Diagnose (steps 4-5), the critic-refine loop; error
taxonomy (surviving difficult words).
"""
from __future__ import annotations

import re
from pathlib import Path

from src.metrics.lexical import content_words, is_acceptable, word_zipf, RARE_ZIPF

_ALLOWLIST_FILE = (Path(__file__).parent.parent.parent
                   / "data" / "lexical_allowlist.txt")
MAX_FINDINGS = 5

_URLISH = re.compile(r"(https?://|www\.|@|\.\w{2,3}(/|$))", re.IGNORECASE)
_NAME_FILLERS = {"for", "of", "the", "and", "von", "der", "des", "für", "am", "im"}


def _proper_name_words(text: str) -> set[str]:
    """Woerter innerhalb mehrgliedriger Eigennamen (>= 2 grossgeschriebene
    Woerter in Folge, Fuellwoerter erlaubt): "Centre for Clinical
    Interventions", "Anonyme Alkoholiker". Eigennamen werden nicht als
    "seltene Woerter" moniert — sie sind Anlaufstellen/Titel, die eine
    ratsuchende Person zum Suchen braucht.
    """
    raw_tokens = text.split()
    names: set[str] = set()
    run: list[str] = []
    cap_count = 0
    for i, raw in enumerate(raw_tokens):
        t = re.sub(r"[^\wäöüÄÖÜß-]", "", raw)
        if not t:
            if cap_count >= 2:
                names.update(w.lower() for w in run)
            run, cap_count = [], 0
            continue
        # Satzanfang zaehlt nicht als Eigennamen-Indiz (deutsche Nomen sind
        # ohnehin gross); Grenze = vorheriges Roh-Token endet mit Satzzeichen.
        at_start = (i == 0) or raw_tokens[i-1].rstrip('"„“')[-1:] in ".!?:"
        is_cap = t[0].isupper() and not at_start
        if is_cap or (run and t.lower() in _NAME_FILLERS):
            run.append(t)
            cap_count += is_cap
        else:
            if cap_count >= 2:
                names.update(w.lower() for w in run)
            run, cap_count = [], 0
        # Token mit Satzzeichen am Ende beendet den Namen ebenfalls
        if raw.rstrip('"„“')[-1:] in ".!?:":
            if cap_count >= 2:
                names.update(w.lower() for w in run)
            run, cap_count = [], 0
    if cap_count >= 2:
        names.update(w.lower() for w in run)
    return names


def load_allowlist() -> set[str]:
    if _ALLOWLIST_FILE.exists():
        return {w.strip().lower() for w in _ALLOWLIST_FILE.read_text().splitlines()
                if w.strip() and not w.startswith("#")}
    return set()


def _stem(w: str) -> str:
    """grober Stamm fuer den Original-Abgleich (Flexion abschneiden)."""
    w = w.lower()
    for suf in ("ungen", "innen", "erin", "est", "ten", "tet", "en", "er",
                "es", "et", "st", "te", "e", "n", "s", "t"):
        if len(w) - len(suf) >= 4 and w.endswith(suf):
            return w[:-len(suf)]
    return w


def critique(draft: str, threshold: float = RARE_ZIPF,
             allowlist: set[str] | None = None,
             source: str | None = None) -> dict:
    """source: wenn gesetzt, werden seltene Woerter, die schon im ORIGINAL
    stehen (Fachbegriffe, Methodennamen, Diagnosen), nicht zum Ersetzen,
    sondern zum Behalten-und-Erklaeren ausgeschrieben — die kanonische
    Einfache-Sprache-Strategie. Loest den Coverage↔Lexik-Konflikt: der Aktor
    waehlte unter Ersetz-Druck vage Huellen ("eine Methode") und nahm dem
    Coverage-Kritiker seine Gewinne wieder ab (EVAL-14316).
    """
    allow = load_allowlist() if allowlist is None else allowlist
    names = _proper_name_words(draft)
    seen: dict[str, float] = {}
    for raw in draft.split():
        if _URLISH.search(raw):
            continue
        for w in content_words(raw):
            wl = w.lower()
            if wl in seen or wl in names:
                continue
            if not is_acceptable(w, allowlist=allow, threshold=threshold):
                seen[wl] = word_zipf(wl)
    # seltenste zuerst, gedeckelt wie beim Regel-Kritiker
    rare = sorted(seen.items(), key=lambda x: x[1])[:MAX_FINDINGS]
    src_low = source.lower() if source else ""
    violations = []
    for w, _ in rare:
        from_source = bool(source) and (_stem(w) in src_low or w in src_low)
        if from_source:
            violations.append(
                f"Fachbegriff aus dem Original: „{w}“ — behalte ihn und erkläre "
                f"ihn beim ersten Auftreten in einfachen Worten "
                f"(Muster: „{w}. Das bedeutet: …“). Nicht durch eine vage "
                f"Umschreibung ersetzen.")
        else:
            violations.append(
                f"Schwieriges oder seltenes Wort: „{w}“ — ersetze es durch ein "
                f"einfaches Wort oder erkläre es direkt im Text in einfachen Worten.")
    words = content_words(draft)
    return {
        "passed": not violations,
        "violations": violations,
        "metrics": {
            "n_rare_unique": len(seen),
            "rare_share": (sum(1 for w in words
                               if w.lower() not in names
                               and not is_acceptable(w, allowlist=allow,
                                                     threshold=threshold))
                           / len(words)) if words else 0.0,
        },
        "rare_words": [w for w, _ in sorted(seen.items(), key=lambda x: x[1])],
    }
