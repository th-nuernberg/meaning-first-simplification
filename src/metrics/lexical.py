"""Lexikalische Einfachheit über Korpusfrequenz (wordfreq, Zipf-Skala 0-8).

Geteilt von scripts/18_lexical_rerank_test.py (Best-of-k-Reranking) und
scripts/19_backtrack_decode_test.py (Backtracking-Decoding).

Akzeptanz-Check für einzelne Wörter mit zwei Abmilderungen der bekannten
Zipf-Artefakte:
- Flexionsformen: seltene Oberflächenform ("akzeptierst") wird über
  Suffix-Stripping auf häufigere Varianten zurückgeführt
- Komposita: unbekannte Zusammensetzungen ("Knochensporne") werden zerlegt;
  akzeptiert, wenn beide Glieder häufig sind
"""
from __future__ import annotations

import re
import statistics

from wordfreq import zipf_frequency

RARE_ZIPF = 3.0   # unterhalb: "seltenes Wort"
MIN_WORD_LEN = 4  # billiger Inhaltswort-Proxy (überspringt der/die/und/ist ...)

# häufige Flexionssuffixe, längste zuerst
_SUFFIXES = ("ungen", "innen", "erin", "est", "ten", "tet", "em", "en", "er",
             "es", "et", "st", "te", "e", "n", "s", "t")
_FUGEN = ("", "s", "n", "es", "en")


def content_words(text: str) -> list[str]:
    words = [re.sub(r"[^\wäöüÄÖÜß-]", "", w) for w in text.split()]
    return [w.lower() for w in words if len(w) >= MIN_WORD_LEN]


def _zipf_deinflected(word: str, min_len: int = MIN_WORD_LEN) -> float:
    """Max-Zipf über Wort, suffix-gestrippte Varianten und Infinitiv-Rekonstruktion."""
    best = zipf_frequency(word, "de")
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= min_len:
            stem = word[: -len(suf)]
            best = max(best, zipf_frequency(stem, "de"),
                       zipf_frequency(stem + "en", "de"),  # akzeptierst → akzeptieren
                       zipf_frequency(stem + "e", "de"))
    return best


def word_zipf(word: str) -> float:
    """Effektive Zipf-Frequenz: direkt, deflektiert oder bestes Kompositum-Minimum."""
    word = word.lower()
    best = _zipf_deinflected(word)
    if best >= RARE_ZIPF:
        return best
    # Bindestrich-Komposita: Glieder einzeln
    if "-" in word:
        parts = [p for p in word.split("-") if p]
        if parts and all(len(p) >= 3 for p in parts):
            best = max(best, min(_zipf_deinflected(p) for p in parts))
        return best
    # geschlossene Komposita: ein Split, optional mit Fugenelement.
    # Mindestlänge 5 pro Glied — kurze Glieder erzeugen Junk-Splits mit
    # zufällig frequenten Teilwörtern ("knochens|porne" → "porn")
    _MIN_PART = 5
    for i in range(_MIN_PART, len(word) - _MIN_PART + 1):
        head, tail = word[:i], word[i:]
        if len(tail) < _MIN_PART:
            continue
        for fuge in _FUGEN:
            if head.endswith(fuge) and len(head) - len(fuge) >= _MIN_PART:
                h = head[: len(head) - len(fuge)] if fuge else head
                best = max(best, min(_zipf_deinflected(h, _MIN_PART),
                                     _zipf_deinflected(tail, _MIN_PART)))
    return best


def is_acceptable(word: str, allowlist: set[str] | None = None,
                  threshold: float = RARE_ZIPF) -> bool:
    """Ist das Wort für Einfache Sprache akzeptabel?"""
    w = re.sub(r"[^\wäöüÄÖÜß-]", "", word).lower()
    if len(w) < MIN_WORD_LEN or any(c.isdigit() for c in w):
        return True
    if allowlist and w in allowlist:
        return True
    return word_zipf(w) >= threshold


def lexical_score(text: str) -> dict:
    """Text-Level-Aggregat: mittlere Zipf-Frequenz + Anteil seltener Wörter.

    Nutzt bewusst die ROHE Oberflächen-Zipf (wie in Script 18), damit die
    Metrik zwischen den Experimenten vergleichbar bleibt; word_zipf() mit
    Deflektion/Komposita ist der (mildere) Akzeptanz-Check fürs Decoding.
    """
    words = content_words(text)
    if not words:
        return {"zipf_mean_content": 0.0, "rare_share": 1.0, "rare_words": []}
    zipfs = [(w, zipf_frequency(w, "de")) for w in words]
    rare = [w for w, z in zipfs if z < RARE_ZIPF]
    return {
        "zipf_mean_content": statistics.mean(z for _, z in zipfs),
        "rare_share": len(rare) / len(words),
        "rare_words": sorted(set(rare)),
    }
