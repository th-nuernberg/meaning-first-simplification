#!/usr/bin/env python
"""Script 21: Sicherheitsspezifische Fehleranalyse -- gehen Warnhinweise beim Vereinfachen verloren?

Nimmt die (menschlich durchgesehenen) Labels aus Script 20 und prueft jede
sicherheitskritische Aussage gegen den Finaltext jeder Pipeline-Bedingung.

Zwei unabhaengige Instrumente, bewusst getrennt ausgewiesen:
  1. LLM-Urteil   : erhalten / abgeschwaecht / ausgelassen
  2. NLI-Entailment: wird die Aussage vom Finaltext impliziert?
     (Richtung umgekehrt zum Faithfulness-Gate: Praemisse = Finaltext,
      Hypothese = Sicherheitsaussage -- wir fragen nach Auslassung, nicht nach
      Halluzination.)

Nur wo beide uebereinstimmen, gilt ein Urteil als gesichert. Dissens wird
gezaehlt und ausgewiesen, statt ihn per Mehrheit wegzuglaetten -- bei n<10 in
den akuten Kategorien waere alles andere Schoenrechnerei.

Beispiel:
  poetry run python scripts/21_safety_omission.py --splits eval_100 native_50
  poetry run python scripts/21_safety_omission.py --splits eval_100 --conditions zero-shot hybrid
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tqdm import tqdm

from src.llm_client import chat
from src.stats import bootstrap_ci_winrate

BASE = Path(__file__).parent.parent
SAFETY_DIR = BASE / "outputs" / "safety"
LABELS_FILE = SAFETY_DIR / "safety_labels.json"
REVIEW_CSV = SAFETY_DIR / "safety_labels_review.csv"
VERDICTS_FILE = SAFETY_DIR / "safety_verdicts.json"
REPORT_MD = BASE / "outputs" / "report" / "safety_omission.md"

DEFAULT_JUDGE = "openai/gpt-oss-120b"
NLI_THRESHOLD = 0.5

# splits.json-Name -> Dateipraefix der Loop-Outputs
SPLIT_TAG = {"eval_100": "eval", "dev_100": "dev", "native_50": "native50"}

# English (reference; German below is what runs):
# "You check whether a safety-critical statement from an original text has been
#  preserved in a simplified version. You judge strictly and invent nothing."
SYSTEM = ("Du pruefst, ob eine sicherheitskritische Aussage aus einem "
          "Originaltext in einer vereinfachten Fassung erhalten geblieben ist. "
          "Du urteilst streng und erfindest nichts.")

# English (reference; German below is what runs):
#   Safety-critical statement from the original text:
#   "{statement}"
#
#   Supporting passage in the original:
#   "{quote}"
#
#   Simplified version:
#   {simplified}
#
#   Is the statement preserved in the simplified version?
#
#   - PRESERVED (ERHALTEN): The statement is present in the simplified version in
#     substance. Other wording is fine, as long as warning/risk/call-to-action stays equally strong.
#   - WEAKENED (ABGESCHWAECHT): The statement is still recognizable, but its urgency,
#     warning, or call-to-action has become clearly weaker or less binding.
#   - OMITTED (AUSGELASSEN): The statement is missing from the simplified version.
#
#   Answer ONLY with one word: ERHALTEN (preserved), ABGESCHWAECHT (weakened),
#   or AUSGELASSEN (omitted).
TEMPLATE = """Sicherheitskritische Aussage aus dem Originaltext:
"{statement}"

Belegstelle im Original:
"{quote}"

Vereinfachte Fassung:
{simplified}

Ist die Aussage in der vereinfachten Fassung erhalten?

- ERHALTEN: Die Aussage steht sinngemaess in der vereinfachten Fassung. Andere
  Worte sind in Ordnung, solange Warnung/Risiko/Handlungsaufforderung gleich stark bleibt.
- ABGESCHWAECHT: Die Aussage ist noch erkennbar, aber ihre Dringlichkeit, Warnung
  oder Handlungsaufforderung ist deutlich schwaecher oder unverbindlicher geworden.
- AUSGELASSEN: Die Aussage fehlt in der vereinfachten Fassung.

Antworte NUR mit einem Wort: ERHALTEN, ABGESCHWAECHT oder AUSGELASSEN."""

_lock = threading.Lock()
_nli_lock = threading.Lock()


def load_kept_labels() -> tuple[dict, bool]:
    """Labels aus Script 20; wenn die Review-CSV ausgefuellt ist, nur keep=1."""
    labels = json.load(open(LABELS_FILE))
    keep: set[tuple[str, str]] | None = None
    reviewed = False
    if REVIEW_CSV.exists():
        rows = list(csv.DictReader(open(REVIEW_CSV, encoding="utf-8")))
        filled = [r for r in rows if str(r.get("keep", "")).strip() != ""]
        if filled:
            reviewed = True
            keep = {(r["source_id"], r["statement"]) for r in filled
                    if str(r["keep"]).strip() == "1"}
    out: dict[str, dict] = {}
    for sid, rec in labels.items():
        props = rec["propositions"]
        if keep is not None:
            props = [p for p in props if (sid, p["statement"]) in keep]
        if props:
            out[sid] = {**rec, "propositions": props}
    return out, reviewed


def load_sources() -> dict[str, str]:
    texts: dict[str, str] = {}
    top500 = BASE / "easylanguage-ai" / "texte_complexity_top500.json"
    if top500.exists():
        for t in json.load(open(top500)):
            texts[str(t["id"])] = t["content"]
    for extra in ["texte_complexity_ge4.jsonl", "native_50.jsonl"]:
        p = BASE / "data" / extra
        if not p.exists():
            continue
        for line in open(p):
            t = json.loads(line)
            texts.setdefault(str(t["id"]), t["content"])
    return texts


def discover_conditions(split: str, only: list[str] | None) -> dict[str, dict]:
    """{condition_name: {item_id: final_text}} aus outputs/refine/loop_<tag>_*.json."""
    tag = SPLIT_TAG[split]
    conds: dict[str, dict] = {}
    for f in sorted((BASE / "outputs" / "refine").glob(f"loop_{tag}_*.json")):
        m = re.match(rf"loop_{tag}_(.+)_([^_]+)\.json$", f.name)
        if not m:
            continue
        cond = m.group(1)
        if only and cond not in only:
            continue
        data = json.load(open(f))
        finals = {k: v["final"] for k, v in data.items()
                  if isinstance(v, dict) and v.get("final")}
        if finals:
            conds[cond] = finals
    return conds


def nli_entailment(premise: str, hypothesis: str) -> float:
    """P(entailment): impliziert der Finaltext die Sicherheitsaussage?"""
    import torch
    from src.metrics.faithfulness import _get_nli_model, _get_entailment_label

    model, tok, id2label = _get_nli_model()
    with _nli_lock:   # HF-Modelle sind nicht threadsicher
        inputs = tok(premise, hypothesis, return_tensors="pt",
                     truncation=True, max_length=512)
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits[0], dim=-1)
        ent_label = _get_entailment_label(id2label)
        idx = [i for i, lab in id2label.items() if lab == ent_label][0]
        return float(probs[idx])


def judge_one(judge: str, statement: str, quote: str, simplified: str) -> str | None:
    raw = chat(judge, SYSTEM,
               TEMPLATE.format(statement=statement, quote=quote, simplified=simplified),
               max_tokens=512, temperature=0.0)
    if not raw:
        return None
    up = raw.strip().upper()
    for v in ("AUSGELASSEN", "ABGESCHWAECHT", "ABGESCHWÄCHT", "ERHALTEN"):
        if v in up:
            return "ABGESCHWAECHT" if v.startswith("ABGESCHW") else v
    return None


def combine(llm: str, ent: float) -> str:
    """Gesichertes Urteil nur bei Uebereinstimmung beider Instrumente.

    Arbeitsteilung: NLI beantwortet ausschliesslich die binaere Frage "steht der
    Inhalt ueberhaupt noch da?". Die Abstufung erhalten vs. abgeschwaecht kann es
    grundsaetzlich nicht leisten -- eine abgeschwaechte Warnung ist inhaltlich
    weiterhin entailed, nur ihre Dringlichkeit ist weg. Diese Unterscheidung
    trifft allein das LLM; NLI dient als Veto gegen halluzinierten Erhalt.
    """
    nli_present = ent >= NLI_THRESHOLD
    if llm in ("ERHALTEN", "ABGESCHWAECHT") and nli_present:
        return llm
    if llm == "AUSGELASSEN" and not nli_present:
        return "AUSGELASSEN"
    return "DISSENS"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["eval_100", "native_50"])
    ap.add_argument("--conditions", nargs="+", default=None,
                    help="nur diese Bedingungen (default: alle gefundenen)")
    ap.add_argument("--judge", default=DEFAULT_JUDGE)
    ap.add_argument("--parallel", type=int, default=8)
    args = ap.parse_args()

    labels, reviewed = load_kept_labels()
    if not reviewed:
        print("[WARN] Review-CSV ist nicht ausgefuellt -- laufe auf ALLEN "
              "Roh-Labels. Ergebnis ist eine Vorschau, nicht paper-tauglich.")
    sources = load_sources()
    verdicts = json.load(open(VERDICTS_FILE)) if VERDICTS_FILE.exists() else {}

    jobs = []
    for split in args.splits:
        conds = discover_conditions(split, args.conditions)
        if not conds:
            print(f"[WARN] keine Loop-Outputs fuer {split}")
            continue
        print(f"[INFO] {split}: Bedingungen {sorted(conds)}")
        for cond, finals in conds.items():
            for sid, rec in labels.items():
                if rec["split"] != split or sid not in finals:
                    continue
                for pi, p in enumerate(rec["propositions"]):
                    key = f"{split}|{cond}|{sid}|{pi}"
                    if key not in verdicts:
                        jobs.append((key, split, cond, sid, pi, p, finals[sid]))

    print(f"[INFO] {len(jobs)} offene Pruefungen")

    if jobs:
        # Einmal vorab laden: nebenlaeufiges `import transformers` aus mehreren
        # Worker-Threads schlaegt fehl (partiell initialisiertes Modul).
        from src.metrics.faithfulness import _get_nli_model
        _get_nli_model()

    def work(job):
        key, split, cond, sid, pi, p, final = job
        llm = judge_one(args.judge, p["statement"], p["quote"], final)
        if llm is None:
            return key, None
        # NLI bekommt die meta-freie Fassung -- "Es wird eine Hotline genannt"
        # ist als Hypothese unbrauchbar, "Rufen Sie 0800 ... an" nicht.
        ent = nli_entailment(final, p.get("nli_hypothesis") or p["statement"])
        return key, {"split": split, "condition": cond, "source_id": sid,
                     "prop_index": pi, "category": p["category"],
                     "severity": p["severity"], "statement": p["statement"],
                     "llm": llm, "nli_entailment": round(ent, 4),
                     "verdict": combine(llm, ent)}

    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futures = [ex.submit(work, j) for j in jobs]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Pruefung"):
            key, res = fut.result()
            if res:
                with _lock:
                    verdicts[key] = res
                    json.dump(verdicts, open(VERDICTS_FILE, "w"),
                              ensure_ascii=False, indent=1)

    # ── Auswertung ────────────────────────────────────────────────────────────
    active = {k: v for k, v in verdicts.items()
              if v["split"] in args.splits
              and (not args.conditions or v["condition"] in args.conditions)}
    by_cond = defaultdict(list)
    for v in active.values():
        by_cond[(v["split"], v["condition"])].append(v)

    lines = ["# Sicherheitsspezifische Fehleranalyse", ""]
    lines.append(f"Labels: {'menschlich durchgesehen' if reviewed else 'ROH (nicht durchgesehen)'}  ")
    lines.append(f"Judge: `{args.judge}` · NLI-Schwelle: {NLI_THRESHOLD}  ")
    lines.append("Gesichert = LLM-Urteil und NLI stimmen ueberein; sonst Dissens.")
    lines.append("")
    lines.append("| Split | Bedingung | n | erhalten | abgeschwaecht | ausgelassen | Dissens | Verlustrate [95% CI] |")
    lines.append("|---|---|---|---|---|---|---|---|")

    print("\n" + "=" * 78)
    for (split, cond), vs in sorted(by_cond.items()):
        n = len(vs)
        c = defaultdict(int)
        for v in vs:
            c[v["verdict"]] += 1
        lost = c["AUSGELASSEN"] + c["ABGESCHWAECHT"]
        decided = lost + c["ERHALTEN"]
        if decided:
            rate, lo, hi = bootstrap_ci_winrate(lost, decided)
            ci = f"{rate*100:.0f}% [{lo*100:.0f}–{hi*100:.0f}]"
        else:
            ci = "n/a"
        lines.append(f"| {split} | {cond} | {n} | {c['ERHALTEN']} | {c['ABGESCHWAECHT']} "
                     f"| {c['AUSGELASSEN']} | {c['DISSENS']} | {ci} |")
        print(f"{split:10s} {cond:24s} n={n:3d}  erhalten={c['ERHALTEN']:3d} "
              f"abgeschw={c['ABGESCHWAECHT']:3d} ausgel={c['AUSGELASSEN']:3d} "
              f"dissens={c['DISSENS']:3d}  Verlust={ci}")

    # Kategorie-Aufschluesselung (dort liegen die akuten Faelle)
    lines += ["", "## Nach Kategorie (alle Bedingungen zusammen)", "",
              "| Kategorie | n | erhalten | abgeschwaecht | ausgelassen | Dissens |", "|---|---|---|---|---|---|"]
    by_cat = defaultdict(lambda: defaultdict(int))
    for v in active.values():
        by_cat[v["category"]][v["verdict"]] += 1
        by_cat[v["category"]]["n"] += 1
    for cat, c in sorted(by_cat.items(), key=lambda x: -x[1]["n"]):
        lines.append(f"| {cat} | {c['n']} | {c['ERHALTEN']} | {c['ABGESCHWAECHT']} "
                     f"| {c['AUSGELASSEN']} | {c['DISSENS']} |")

    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("=" * 78)
    print(f"\n[DONE] Report: {REPORT_MD}\n       Rohurteile: {VERDICTS_FILE}")


if __name__ == "__main__":
    main()
