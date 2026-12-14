#!/usr/bin/env python
"""Script 23: Self-Preference-Check der Study-1-Judges.

Beantwortet den offenen Reviewer-Punkt: bevorzugen Judges ihre eigenen
Generierungen? Grundlage ist die per exaktem Textabgleich gegen
Generierungsjob 79 bewiesene Provenienz (data/study1_feature_provenance.json,
500/500 woertliche Treffer) — keine LLARS-Metadaten noetig.

Generatoren in Study 1: Mistral-Small-3.2, Magistral, Llama-3.3-70B,
Llama-3.1-405B, Llama-3.1-8B. Von den fuenf Judges besitzen drei eigene
Texte (Mistral-3.2, Magistral, Llama-3.3-70B); GPT-OSS-120B und
Mistral-Small-4 haben keine — der validierte Judge ist in Study 1
konstruktionsbedingt frei von Self-Preference.

Messung je Judge J mit eigenen Texten (Rang 1 = bester von 5):
  Peer-Vergleich:  Δ_peer = mean[ rank_andere(f) − rank_J(f) ]  ueber eigene f
  (>0: J rankt eigene Texte besser als die anderen Judges DIESELBEN Texte).
Das ist die einzig valide Metrik: ein naiver human-verankerter Kontrast
(Overrating eigener vs. fremder Texte) ist durch die Generator-Qualitaet
konfundiert — Decken-/Boden-Effekt: JEDER Judge "unterschaetzt" die menschlich
besten Texte (Mistral-3.2, Ø-Rang 1.77) und "ueberschaetzt" die schwaechsten
(L3.1-8B, Ø-Rang 4.49). Kontrolliert man das, kuerzt sich der menschliche
Anker algebraisch heraus und es bleibt exakt Δ_peer. Die Overrating-Matrix
(Judge × Generator) wird als Kontext mitberichtet.
CIs: Bootstrap ueber Items (10k Resamples).

  poetry run python scripts/26_self_preference.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

BASE = Path(__file__).parent.parent
PROV_FILE = BASE / "data" / "study1_feature_provenance.json"
JUDGE_FILE = BASE / "outputs" / "scores" / "llm_judge_scores.json"
SCENARIO_FILE = BASE / "scenario-177-results.json"
REPORT = BASE / "outputs" / "report" / "self_preference.md"

# identisch zu Script 05
BUCKET_ORDER = {"Gut": 0, "Mittel": 1, "Schlecht": 2}
MAX_FULL_RANK_SCORE = 24
DEFAULT_RATERS = {"rater_1", "rater_2", "rater_3", "rater_4"}

N_BOOT = 10_000
SEED = 42


def human_ranks() -> dict[int, dict[int, float]]:
    """{item_id: {feature_id: Rang 1..5 (1 = bester, Ties gemittelt)}}"""
    data = json.load(open(SCENARIO_FILE))["results"]
    scores = defaultdict(list)
    item_of = {}
    for r in data:
        if r.get("type") != "ranking" or r.get("username") not in DEFAULT_RATERS:
            continue
        q = MAX_FULL_RANK_SCORE - (BUCKET_ORDER[r["bucket"]] * 10 + r["ranking_value"])
        scores[r["feature_id"]].append(q)
        item_of[r["feature_id"]] = r["item_id"]
    agg = {fid: float(np.mean(v)) for fid, v in scores.items()}
    per_item = defaultdict(dict)
    for fid, q in agg.items():
        per_item[item_of[fid]][fid] = q
    ranks: dict[int, dict[int, float]] = {}
    for iid, fq in per_item.items():
        fids = list(fq)
        qual = np.array([fq[f] for f in fids])
        order = (-qual).argsort()
        # Ties als Durchschnittsrang
        r = np.empty(len(fids))
        r[order] = np.arange(1, len(fids) + 1)
        for tie_q in set(qual):
            m = qual == tie_q
            if m.sum() > 1:
                r[m] = r[m].mean()
        ranks[iid] = {f: float(x) for f, x in zip(fids, r)}
    return ranks


def judge_ranks() -> dict[str, dict[int, dict[int, float]]]:
    """{judge: {item_id: {feature_id: Rang 1..5}}} aus den rankings-Listen."""
    raw = json.load(open(JUDGE_FILE))
    out: dict[str, dict[int, dict[int, float]]] = {}
    for judge, items in raw.items():
        ji = {}
        for iid_s, rec in items.items():
            if not rec or not rec.get("rankings") or not rec.get("letter_map"):
                continue
            lm = {k: int(v) for k, v in rec["letter_map"].items()}
            ranking = [lm[l] for l in rec["rankings"] if l in lm]
            if len(ranking) != 5:
                continue
            ji[int(iid_s)] = {fid: float(pos + 1) for pos, fid in enumerate(ranking)}
        out[judge] = ji
    return out


def boot_ci(per_item_vals: list[float]) -> tuple[float, float, float]:
    rng = np.random.default_rng(SEED)
    arr = np.array(per_item_vals)
    means = rng.choice(arr, size=(N_BOOT, len(arr)), replace=True).mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    prov = {int(k): v for k, v in json.load(open(PROV_FILE)).items()}
    gen_of = {fid: v["model"] for fid, v in prov.items()}
    jr = judge_ranks()
    hr = human_ranks()
    judges = list(jr)
    generator_judges = [j for j in judges if any(m == j for m in gen_of.values())]

    lines = ["# Self-Preference-Check (Study 1)", "",
             "Provenienz: exakter Textabgleich gegen Generierungsjob 79 "
             "(500/500 woertliche Treffer). Rang 1 = bester von 5. "
             f"Bootstrap-CIs ueber Items ({N_BOOT} Resamples).", ""]

    no_own = [j for j in judges if j not in generator_judges]
    lines.append(f"Ohne eigene Study-1-Texte (Self-Preference strukturell "
                 f"ausgeschlossen): {', '.join(no_own)}")
    lines.append("")
    lines.append("| Judge | n eigene | Δ_peer [95% CI] |")
    lines.append("|---|---|---|")

    print(f"Judges mit eigenen Texten: {generator_judges}")
    print(f"Ohne eigene Texte: {no_own}\n")

    for J in generator_judges:
        peer_deltas = []
        n_own = 0
        for iid, ranks_J in jr[J].items():
            own = [f for f in ranks_J if gen_of.get(f) == J]
            if not own:
                continue
            others = [o for o in judges if o != J and iid in jr[o]]
            if not others:
                continue
            n_own += len(own)
            d = [float(np.mean([jr[o][iid][f] for o in others])) - ranks_J[f]
                 for f in own]
            peer_deltas.append(float(np.mean(d)))
        mp, lp, hp = boot_ci(peer_deltas)
        sig_p = "*" if lp > 0 or hp < 0 else " "
        print(f"{J}")
        print(f"   eigene Texte: {n_own} ueber {len(peer_deltas)} Items")
        print(f"   Δ_peer = {mp:+.2f} Raenge [{lp:+.2f}, {hp:+.2f}] {sig_p}\n")
        lines.append(f"| {J} | {n_own} | {mp:+.2f} [{lp:+.2f}, {hp:+.2f}]{sig_p} |")

    # Kontext: Overrating-Matrix (human_rank - judge_rank) je Judge × Generator.
    # Zeigt den Qualitaetsgradienten, der den naiven human-verankerten
    # Kontrast konfundiert -- und nebenbei, welcher Judge den menschlichen
    # Raengen am naechsten kommt.
    gens = sorted({m for m in gen_of.values()},
                  key=lambda g: np.mean([hr[i][f] for i in hr for f in hr[i]
                                         if gen_of.get(f) == g]))
    lines += ["", "## Kontext: Overrating (human − judge) je Judge × Generator", "",
              "| Judge | " + " | ".join(g.split("/")[-1] for g in gens) + " | Ø\\|abw\\| |",
              "|" + "---|" * (len(gens) + 2)]
    print("Overrating-Matrix (human − judge; >0 = Judge wohlwollender als Menschen):")
    for J in judges:
        row, absdev = [], []
        for g in gens:
            vals = [hr[iid][f] - jr[J][iid][f] for iid in jr[J] if iid in hr
                    for f in jr[J][iid] if gen_of.get(f) == g and f in hr[iid]]
            row.append(float(np.mean(vals)))
            absdev.extend(abs(v) for v in vals)
        mark = " (eigene Texte vorhanden)" if J in generator_judges else ""
        print(f"  {J:48s} " + " ".join(f"{v:+.2f}" for v in row) + mark)
        lines.append(f"| {J} | " + " | ".join(f"{v:+.2f}" for v in row)
                     + f" | {np.mean(absdev):.2f} |")

    lines += ["", "Δ_peer > 0: Judge rankt eigene Texte besser als die uebrigen "
              "vier Judges dieselben Texte; `*` = 95%-CI schliesst 0 aus.  ",
              "Matrix: monotoner Qualitaetsgradient bei ALLEN Judges "
              "(Decken-/Boden-Effekt) — daher ist nur der Peer-Vergleich als "
              "Self-Preference-Mass valide."]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[DONE] → {REPORT}")


if __name__ == "__main__":
    main()
