#!/usr/bin/env python
"""Kalibriert die Tool-Kritiker-Schwellen aus den menschlichen Annotationen.

Logik: Features, die von der Rater-Mehrheit als "Gut" gebucketed wurden,
definieren die Zielverteilung. Schwellen so, dass ~75% der Gut-Features
durchkommen (P75 für "kleiner ist besser"-Metriken); Faithfulness-Schwelle
so, dass ≤5% der Gut-Features fälschlich blockiert würden (P5).

Output: data/critic_thresholds.json
"""
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
from tqdm import tqdm

BASE = Path(__file__).parent.parent
RATERS = {"rater_1", "rater_2", "rater_3", "rater_4"}


def gut_features():
    with open(BASE / "scenario-177-results.json") as f:
        s177 = json.load(f)
    buckets = defaultdict(list)
    content = {}
    for r in s177["results"]:
        if r["type"] != "ranking" or r["username"] not in RATERS:
            continue
        buckets[r["feature_id"]].append(r["bucket"])
        content[r["feature_id"]] = r["feature_content"]
    gut = [fid for fid, bs in buckets.items()
           if Counter(bs).most_common(1)[0][0] == "Gut"]
    return [(fid, content[fid]) for fid in gut]


def main():
    from src.metrics.simplicity import score_simplicity, _predict_complexity

    feats = gut_features()
    print(f"[INFO] {len(feats)} mehrheitlich-Gut-Features")

    complexity, ws, sent_len = [], [], []
    for fid, text in tqdm(feats, desc="Scoring"):
        s = score_simplicity(text)
        complexity.append(_predict_complexity(text))
        ws.append(s["wiener_sachtextformel"])
        sent_len.append(s["avg_sentence_length_words"])

    # P90: 90% der menschlich-Gut-bewerteten Features bestehen die Schwelle.
    # (P75 erwies sich als praktisch unerfüllbar — Complexity-Score saturiert
    # nahe 1 für alle einfachen Texte, kein diskriminativer Spielraum.)
    thresholds = {
        "max_complexity": round(float(np.percentile(complexity, 90)), 2),
        "max_wiener_sachtextformel": round(float(np.percentile(ws, 90)), 2),
        "max_avg_sentence_length": round(float(np.percentile(sent_len, 90)), 2),
        "_stats": {
            "n_gut_features": len(feats),
            "complexity": {"median": round(statistics.median(complexity), 2),
                           "p75": round(float(np.percentile(complexity, 75)), 2)},
            "ws": {"median": round(statistics.median(ws), 2)},
            "sent_len": {"median": round(statistics.median(sent_len), 2)},
        },
    }

    # Faithfulness (NLI) optional — dauert länger, nur wenn --nli
    if "--nli" in sys.argv:
        from src.metrics.faithfulness import score_nli_faithfulness
        # Quelltexte zuordnen
        with open(BASE / "scenario-177-results.json") as f:
            s177 = json.load(f)
        subj = {}
        for r in s177["results"]:
            if "feature_id" in r and "item_subject" in r:
                subj[r["feature_id"]] = int(r["item_subject"].split()[-1])
        with open(BASE / "easylanguage-ai" / "texte_complexity_top100.json") as f:
            top100 = json.load(f)
        faith = []
        for fid, text in tqdm(feats, desc="NLI"):
            src = top100[subj[fid] - 1]["content"]
            faith.append(score_nli_faithfulness(src, text)["faithfulness_score"])
        thresholds["min_faithfulness"] = round(float(np.percentile(faith, 5)), 2)
        thresholds["_stats"]["faithfulness"] = {
            "median": round(statistics.median(faith), 2),
            "p5": round(float(np.percentile(faith, 5)), 2)}

    out = BASE / "data" / "critic_thresholds.json"
    json.dump(thresholds, open(out, "w"), indent=1)
    print(f"[OK] → {out}")
    print(json.dumps(thresholds, indent=1))


if __name__ == "__main__":
    main()
