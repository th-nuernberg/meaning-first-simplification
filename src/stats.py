"""Statistische Härtung: Bootstrap-CIs, Krippendorff's α, Paarvergleiche.

Verwendet von scripts/16_statistics.py und den Report-Generatoren.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr, wilcoxon


RNG_SEED = 42


def bootstrap_ci_mean(values, n_boot: int = 10_000, ci: float = 0.95, seed: int = RNG_SEED):
    """Bootstrap-CI für den Mittelwert einer Stichprobe (z.B. per-Item-ρ)."""
    values = np.asarray([v for v in values if v == v])  # NaN raus
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return float(values.mean()), float(lo), float(hi)


def bootstrap_ci_winrate(wins: int, total: int, n_boot: int = 10_000,
                         ci: float = 0.95, seed: int = RNG_SEED):
    """Bootstrap-CI für eine Win-Rate (Duell-Auswertung)."""
    outcomes = np.array([1] * wins + [0] * (total - wins))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, total, size=(n_boot, total))
    rates = outcomes[idx].mean(axis=1)
    lo, hi = np.percentile(rates, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return wins / total, float(lo), float(hi)


def paired_rho_test(rhos_a, rhos_b):
    """Wilcoxon-Signed-Rank über per-Item-ρ zweier Bedingungen (gepaart).

    Nur Items verwenden, die in beiden Bedingungen vorhanden sind
    (Aufrufer muss alignen). Gibt (statistic, p) zurück.
    """
    a = np.asarray(rhos_a)
    b = np.asarray(rhos_b)
    mask = (a == a) & (b == b)
    if mask.sum() < 10:
        return None, None
    diff = a[mask] - b[mask]
    if np.allclose(diff, 0):
        return 0.0, 1.0
    stat, p = wilcoxon(a[mask], b[mask])
    return float(stat), float(p)


def holm_correction(pvals: dict) -> dict:
    """Holm-Bonferroni-Korrektur. pvals: {label: p} → {label: p_korrigiert}."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    corrected = {}
    running_max = 0.0
    for i, (label, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running_max = max(running_max, adj)
        corrected[label] = running_max
    return corrected


def krippendorff_alpha_ordinal(rating_matrix):
    """Krippendorff's α (ordinal) über eine Rater×Unit-Matrix mit NaN für fehlend.

    rating_matrix: 2D-Array (n_rater, n_units).
    """
    import krippendorff
    return float(krippendorff.alpha(
        reliability_data=np.asarray(rating_matrix, dtype=float),
        level_of_measurement="ordinal",
    ))
