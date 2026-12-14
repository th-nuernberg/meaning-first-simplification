#!/usr/bin/env python
"""Script 36: Judge-v2 gegen die Human-Ground-Truth der Validierungsstudie.

Frage (2026-07-21): Welche Korrelation hat das content-first-Protokoll
(judge v2, Skript 27) mit den 1.465 Human-Urteilen — dieselbe Messung, mit
der Judge v1 validiert wurde?

Doppelboden, der die Interpretation rahmt: Die Human-Urteile sind
kriteriumsgebunden (dieselben 16 formlastigen Regeln). Eine hohe
Gesamtkorrelation hiesse, v2 misst dieselbe Achse wie v1; eine niedrige ist
unter der Blindfleck-These erwartbar. Informativ ist die Dekomposition:
Paare, die die Content-Stage entscheidet, vs. Paare im Form-Fallback.

Design (keine neuen Judge-Calls fuer die Form-Stufe):
  1. content_score() aus Skript 27 fuer alle 500 Validierungs-Kandidaten
     (Extraktion je Quelle gecacht; Confirmation 1 Call je Kandidat;
     Gate-NLI lokal + LLM-Bestaetigung der Verdachtssaetze).
  2. Form-Verdicts je Paar aus dem Swap-Experiment (Skript 08,
     position_bias_gpt120b.json): majority = swap-debiased, naive = Einzel-Call.
  3. v2-Verdict je Paar und Margin: |Delta content| > margin -> Inhalt
     entscheidet, sonst Form-Majority; Deadlock -> Tie (0.5 Wins).
  4. Kennzahlen wie in der Validierung: pro Item Spearman(win-rates_5, q_5),
     Mittel ueber Items, Bootstrap-CI (10k, Item-Resampling). Dazu
     Paar-Ebene: Agreement mit Human-Praeferenz, dekomponiert.

  poetry run python scripts/36_judge_v2_validation.py --limit 2   # Smoke
  poetry run python scripts/36_judge_v2_validation.py --parallel 6
"""
from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

BASE = Path(__file__).parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "scripts"))

mod06 = importlib.import_module("06_llm_judge_eval")
mod27 = importlib.import_module("27_judge_v2")

SWAP_FILE = BASE / "outputs" / "scores" / "position_bias_gpt120b.json"
CONTENT_FILE = BASE / "outputs" / "scores" / "judge_v2_validation_content.json"
REPORT_FILE = BASE / "outputs" / "report" / "judge_v2_validation.md"
MARGINS = (0.05, 0.10, 0.15)
BOOTSTRAP_N = 10_000
RANDOM_SEED = 42


# ── Daten ──────────────────────────────────────────────────────────────────────

def load_validation():
    results = mod06.load_scenario(mod06.SCENARIO_FILE)
    top100 = mod06.load_top100(mod06.TOP100_FILE)
    source_map = mod06.build_source_map(top100)
    items = mod06.build_items(results, source_map)
    human_q = mod06.compute_human_quality(results, mod06.DEFAULT_RATERS)
    return items, human_q


def load_swap_pairs() -> dict[str, dict]:
    """{item_id: {frozenset({fid,fid}): {"majority": fid|None, "naive": fid|None}}}"""
    raw = json.load(open(SWAP_FILE))
    out: dict[str, dict] = {}
    for item_id, pairs in raw.items():
        rec: dict = {}
        for key, p in pairs.items():
            lm = {k: int(v) for k, v in p.get("label_map", {}).items()}
            fids = frozenset(int(x) for x in key.split(":"))

            def resolve(letter):
                return lm.get(letter) if letter in lm else None

            rec[fids] = {"majority": resolve(p.get("winner")),
                         "naive": resolve(p.get("naive_winner"))}
        out[item_id] = rec
    return out


# ── Content-Scores (crash-safe, parallel) ──────────────────────────────────────

def compute_content_scores(items: dict, item_ids: list, parallel: int) -> dict[int, dict]:
    scores: dict[str, dict] = (json.load(open(CONTENT_FILE))
                               if CONTENT_FILE.exists() else {})
    lock = threading.Lock()
    todo = []
    for iid in item_ids:
        src = items[iid]["source_text"]
        for f in items[iid]["features"]:
            if str(f["feature_id"]) not in scores:
                todo.append((f["feature_id"], src, f["content"]))
    print(f"[INFO] Content-Scores: {len(scores)} im Cache, {len(todo)} zu rechnen")

    def work(fid, src, text):
        return fid, mod27.content_score(src, text)

    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futures = [ex.submit(work, *t) for t in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            fid, cs = fut.result()
            with lock:
                scores[str(fid)] = cs
                CONTENT_FILE.parent.mkdir(parents=True, exist_ok=True)
                json.dump(scores, open(CONTENT_FILE, "w"),
                          ensure_ascii=False, indent=1)
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} Kandidaten gescort")
    return {int(k): v for k, v in scores.items()}


# ── Verdicts je Paar ──────────────────────────────────────────────────────────

def pair_verdict(fid_a: int, fid_b: int, cs: dict, form: dict,
                 mode: str, margin: float | None = None):
    """Sieger-fid, None bei Tie. mode: form-majority|form-naive|content|v2."""
    if mode in ("form-majority", "form-naive"):
        return form["majority" if mode == "form-majority" else "naive"]
    delta = cs[fid_a]["score"] - cs[fid_b]["score"]
    if mode == "content":
        if delta == 0:
            return None
        return fid_a if delta > 0 else fid_b
    if mode == "v2":
        if abs(delta) > margin:
            return fid_a if delta > 0 else fid_b
        return form["majority"]
    raise ValueError(mode)


def winrates(item_pairs: dict, fids: list[int], cs: dict, mode: str,
             margin: float | None = None) -> dict[int, float]:
    wins = {fid: 0.0 for fid in fids}
    counts = {fid: 0 for fid in fids}
    for pair, form in item_pairs.items():
        a, b = sorted(pair)
        if a not in cs or b not in cs:
            continue
        w = pair_verdict(a, b, cs, form, mode, margin)
        counts[a] += 1
        counts[b] += 1
        if w is None:
            wins[a] += 0.5
            wins[b] += 0.5
        elif w in wins:
            wins[w] += 1.0
    return {fid: wins[fid] / counts[fid] for fid in fids if counts[fid]}


# ── Kennzahlen ────────────────────────────────────────────────────────────────

def per_item_rhos(items, item_ids, swap, human_q, cs, mode, margin=None):
    rhos = []
    for iid in item_ids:
        if iid not in swap:
            continue
        fids = [f["feature_id"] for f in items[iid]["features"]]
        wr = winrates(swap[iid], fids, cs, mode, margin)
        xs, ys = [], []
        for fid in fids:
            if fid in wr and fid in human_q:
                xs.append(wr[fid])
                ys.append(human_q[fid]["human_quality"])
        if len(xs) >= 3 and len(set(xs)) > 1 and len(set(ys)) > 1:
            rho, _ = spearmanr(xs, ys)
            if not np.isnan(rho):
                rhos.append(rho)
    return rhos


def content_metric_rhos(items, item_ids, human_q, cs):
    """Metrik-Stil: Spearman(content_score_5, q_5) pro Item."""
    rhos = []
    for iid in item_ids:
        xs, ys = [], []
        for f in items[iid]["features"]:
            fid = f["feature_id"]
            if fid in cs and fid in human_q:
                xs.append(cs[fid]["score"])
                ys.append(human_q[fid]["human_quality"])
        if len(xs) >= 3 and len(set(xs)) > 1 and len(set(ys)) > 1:
            rho, _ = spearmanr(xs, ys)
            if not np.isnan(rho):
                rhos.append(rho)
    return rhos


def boot_ci(rhos, n=BOOTSTRAP_N, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    arr = np.array(rhos)
    means = [arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def pair_level(items, item_ids, swap, human_q, cs, margin):
    """Paar-Dekomposition bei gegebener Margin.

    Fuer Paare mit Human-Praeferenz (Delta q != 0): Agreement je Instrument,
    getrennt nach content-decided vs. Form-Fallback; plus die Konfliktzelle
    (Content- und Form-Urteil widersprechen sich) mit Human-Votum.
    """
    stats = {"n_pairs": 0, "n_human_pref": 0, "content_decided": 0,
             "agree": {"form-majority": [0, 0], "content-decided-v2": [0, 0],
                       "fallback-form": [0, 0]},
             "conflict": {"n": 0, "human_with_content": 0, "human_with_form": 0}}
    for iid in item_ids:
        if iid not in swap:
            continue
        for pair, form in swap[iid].items():
            a, b = sorted(pair)
            if a not in cs or b not in cs:
                continue
            stats["n_pairs"] += 1
            qa = human_q.get(a, {}).get("human_quality")
            qb = human_q.get(b, {}).get("human_quality")
            if qa is None or qb is None or qa == qb:
                continue
            stats["n_human_pref"] += 1
            human = a if qa > qb else b
            delta = cs[a]["score"] - cs[b]["score"]
            decided_by_content = abs(delta) > margin
            fm = form["majority"]
            if fm is not None:
                cell = stats["agree"]["form-majority"]
                cell[0] += fm == human
                cell[1] += 1
            if decided_by_content:
                stats["content_decided"] += 1
                cw = a if delta > 0 else b
                cell = stats["agree"]["content-decided-v2"]
                cell[0] += cw == human
                cell[1] += 1
                if fm is not None and fm != cw:
                    stats["conflict"]["n"] += 1
                    stats["conflict"]["human_with_content"] += human == cw
                    stats["conflict"]["human_with_form"] += human == fm
            elif fm is not None:
                cell = stats["agree"]["fallback-form"]
                cell[0] += fm == human
                cell[1] += 1
    return stats


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="nur N Items (Smoke)")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--analyse-only", action="store_true",
                    help="keine neuen Scores rechnen, nur auswerten")
    args = ap.parse_args()

    items, human_q = load_validation()
    swap = load_swap_pairs()
    item_ids = sorted(i for i in items if str(i) in swap or i in swap)
    # Swap-Keys sind Strings — Items auf String-Keys normalisieren
    swap = {int(k): v for k, v in swap.items()}
    item_ids = sorted(i for i in items if i in swap)
    if args.limit:
        item_ids = item_ids[: args.limit]
    print(f"[INFO] {len(item_ids)} Items mit Swap-Verdicts, "
          f"{sum(len(items[i]['features']) for i in item_ids)} Kandidaten")

    if args.analyse_only:
        cs = {int(k): v for k, v in json.load(open(CONTENT_FILE)).items()}
    else:
        cs = compute_content_scores(items, item_ids, args.parallel)

    lines = ["# Judge-v2 vs. Human-Ground-Truth (Validierungsstudie)", ""]
    lines.append(f"Items: {len(item_ids)}; Kandidaten mit Content-Score: "
                 f"{sum(1 for i in item_ids for f in items[i]['features'] if f['feature_id'] in cs)}")
    lines.append("")
    lines.append("| Instrument | mean ρ | 95% CI | n Items |")
    lines.append("|---|---|---|---|")

    def report_mode(label, mode, margin=None):
        rhos = per_item_rhos(items, item_ids, swap, human_q, cs, mode, margin)
        lo, hi = boot_ci(rhos)
        line = (f"| {label} | {np.mean(rhos):+.3f} | [{lo:+.2f}, {hi:+.2f}] "
                f"| {len(rhos)} |")
        lines.append(line)
        print(line)

    report_mode("Form-Judge, swap-debiased (Sanity ≈ +0.60)", "form-majority")
    report_mode("Form-Judge, naive Einzel-Call (Sanity ≈ +0.53)", "form-naive")
    report_mode("Content-Score allein (Duell per Vorzeichen)", "content")
    for m in MARGINS:
        report_mode(f"Judge v2 (Margin {m:.2f})", "v2", m)

    rhos_metric = content_metric_rhos(items, item_ids, human_q, cs)
    lo, hi = boot_ci(rhos_metric)
    line = (f"| Content-Score als Metrik (kein Duell) | {np.mean(rhos_metric):+.3f} "
            f"| [{lo:+.2f}, {hi:+.2f}] | {len(rhos_metric)} |")
    lines.append(line)
    print(line)

    lines.append("")
    lines.append("## Paar-Dekomposition (Agreement mit Human-Präferenz, Δq≠0)")
    for m in MARGINS:
        st = pair_level(items, item_ids, swap, human_q, cs, m)
        lines.append("")
        lines.append(f"### Margin {m:.2f}")
        lines.append(f"- Paare gesamt {st['n_pairs']}, mit Human-Präferenz "
                     f"{st['n_human_pref']}, davon content-decided "
                     f"{st['content_decided']}")
        for k, (agree, n) in st["agree"].items():
            if n:
                lines.append(f"- {k}: {agree}/{n} = {100*agree/n:.0f}%")
        c = st["conflict"]
        if c["n"]:
            lines.append(f"- Konfliktpaare (Content- vs. Form-Urteil): {c['n']} — "
                         f"Human folgt Content {c['human_with_content']}, "
                         f"Form {c['human_with_form']}")
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[DONE] → {REPORT_FILE}")


if __name__ == "__main__":
    main()
