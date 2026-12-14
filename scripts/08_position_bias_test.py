"""
Script 08: Position bias test for pairwise LLM judges.

Problem: LLM judges often prefer the text appearing first (or second) regardless
of actual quality — position bias. This inflates or deflates win-rates systematically.

Method (user-proposed):
  For each pair (X, Y):
    Round 1: call [X first, Y second] AND [Y first, X second]  → 2 votes
    If 2-0 → clear winner, stop
    If 1-1 (tie/bias) → Round 2: 2 more calls → need 3/4 majority
    Continue until even-number majority (max MAX_ROUNDS rounds)

Outputs:
  - Per-pair bias rate (% pairs needing >1 round)
  - Position preference (does model prefer position-1 or position-2?)
  - Spearman ρ comparison: naive vs. debiased win-rate vs. human quality
  - Cross-model comparison table

Usage:
    poetry run python scripts/08_position_bias_test.py --model mistral32
    poetry run python scripts/08_position_bias_test.py --model magistral
    poetry run python scripts/08_position_bias_test.py --model gpt120b
    poetry run python scripts/08_position_bias_test.py --report-only   # Combined report
"""

from __future__ import annotations

import sys, os, json, re, random, statistics, argparse, time, threading
from collections import defaultdict
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from scipy.stats import spearmanr
from tabulate import tabulate
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

from src.config import SCORES_DIR, REPORT_DIR, RANDOM_SEED

# ── Model registry ─────────────────────────────────────────────────────────────

CLUSTER_URL     = os.getenv("CLUSTER_URL",     "https://cluster.example.org/llmproxy/v1")
CLUSTER_API_KEY = os.getenv("CLUSTER_API_KEY", "")
IONOS_URL       = os.getenv("IONOS_BASE_URL",  "https://openai.inference.de-txl.ionos.com/v1")
IONOS_API_KEY   = os.getenv("IONOS_API_KEY",   "")

MODEL_REGISTRY = {
    "mistral32": {
        "model_id":   "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
        "short":      "Mistral-Small-3.2",
        "api_url":    CLUSTER_URL,
        "api_key":    CLUSTER_API_KEY,
        "thinking":   False,
        "max_tokens": 10,
        "temperature": 0.0,
    },
    "magistral": {
        "model_id":   "mistralai/Magistral-Small-2509",
        "short":      "Magistral-Small",
        "api_url":    CLUSTER_URL,
        "api_key":    CLUSTER_API_KEY,
        "thinking":   True,
        "max_tokens": 2048,
        "temperature": 0.0,
    },
    "gpt120b": {
        "model_id":   "openai/gpt-oss-120b",
        "short":      "GPT-OSS-120B",
        "api_url":    IONOS_URL,
        "api_key":    IONOS_API_KEY,
        "thinking":   True,
        "max_tokens": 2048,
        "temperature": 0.0,
    },
    "llama70b": {
        "model_id":   "meta-llama/Llama-3.3-70B-Instruct",
        "short":      "Llama-3.3-70B",
        "api_url":    IONOS_URL,
        "api_key":    IONOS_API_KEY,
        "thinking":   False,
        "max_tokens": 10,
        "temperature": 0.0,
    },
    "medium": {
        "model_id":   "mistralai/Mistral-Medium-3.5-128B",
        "short":      "Mistral-Medium-3.5",
        "api_url":    CLUSTER_URL,
        "api_key":    CLUSTER_API_KEY,
        "thinking":   False,
        "max_tokens": 10,
        "temperature": 0.0,
    },
    "mistral4": {
        "model_id":   "mistralai/Mistral-Small-4-119B-2603",
        "short":      "Mistral-Small-4",
        "api_url":    CLUSTER_URL,
        "api_key":    CLUSTER_API_KEY,
        "thinking":   False,
        "max_tokens": 10,
        "temperature": 0.0,
    },
    "qwen35b": {
        "model_id":   "Qwen/Qwen3.6-35B-A3B-FP8",
        "short":      "Qwen3.6-35B",
        "api_url":    CLUSTER_URL,
        "api_key":    CLUSTER_API_KEY,
        "thinking":   True,
        "max_tokens": 2048,
        "temperature": 0.0,
    },
}

# ── Constants ──────────────────────────────────────────────────────────────────

SCENARIO_FILE = Path(__file__).parent.parent / "scenario-177-results.json"
TOP100_FILE   = Path(__file__).parent.parent / "easylanguage-ai" / "texte_complexity_top100.json"
PROMPT_FILE   = Path(__file__).parent.parent / "prompts" / "simplification_simple.md"

LETTERS      = ["A", "B", "C", "D", "E"]
MAX_ROUNDS   = 4      # max rounds per pair (2, 4, 6, 8 calls — always even)
MAX_RETRIES  = 3
TIMEOUT      = 90     # seconds per call (higher for thinking models)

BUCKET_ORDER     = {"Gut": 0, "Mittel": 1, "Schlecht": 2}
MAX_FULL_RANK    = 24
DEFAULT_RATERS   = {"rater_1", "rater_2", "rater_3", "rater_4"}

# ── Prompt ─────────────────────────────────────────────────────────────────────

def _load_rules(path: Path) -> str:
    text  = path.read_text(encoding="utf-8")
    lines = text.strip().split("\n")
    start = next((i for i, l in enumerate(lines) if l.strip().startswith("1.")), 0)
    end   = next(
        (i for i, l in enumerate(lines) if i > start and "Überarbeite den folgenden Text" in l),
        len(lines),
    )
    return "\n".join(lines[start:end]).strip()

RULES_TEXT = _load_rules(PROMPT_FILE) if PROMPT_FILE.exists() else ""

# English (reference; German below is what runs):
# "You are an expert in Easy Language (plain German) and evaluate texts according
#  to the 16 simplification rules."
SYSTEM_PROMPT = (
    "Du bist Experte für Einfache Sprache und bewertest Texte nach den 16 Vereinfachungsregeln."
)

def build_pair_prompt(source: str, label_first: str, text_first: str,
                      label_second: str, text_second: str) -> str:
    # English (reference; German below is what runs):
    #   Original text:
    #   {source}
    #
    #   The 16 rules of Easy Language:
    #   {RULES_TEXT}
    #
    #   Important: Do not omit any content. Do not add any new content. Do not change the meaning.
    #
    #   Which of the two simplified texts complies better with the 16 rules?
    #
    #   Text {label_first}:
    #   {text_first}
    #
    #   Text {label_second}:
    #   {text_second}
    #
    #   Answer ONLY with the letter of the better text: {label_first} or {label_second}
    return f"""Originaltext:
{source}

Die 16 Regeln der Einfachen Sprache:
{RULES_TEXT}

Wichtig: Lasse keine Inhalte weg. Füge keine neuen Inhalte hinzu. Verändere nicht die Bedeutung.

Welcher der beiden vereinfachten Texte hält die 16 Regeln besser ein?

Text {label_first}:
{text_first}

Text {label_second}:
{text_second}

Antworte NUR mit dem Buchstaben des besseren Textes: {label_first} oder {label_second}"""


# ── API call ───────────────────────────────────────────────────────────────────

def _extract_content(response) -> str:
    """Extract text from response, falling back to reasoning_content for thinking models."""
    msg = response.choices[0].message
    content = msg.content
    if content is None:
        # Thinking/reasoning models: output is in reasoning_content
        d = response.choices[0].model_dump()
        content = d.get("message", {}).get("reasoning_content", "") or ""
    return (content or "").strip()


def call_pair(source: str, label_first: str, text_first: str,
              label_second: str, text_second: str,
              model_cfg: dict) -> str | None:
    """
    Call model for a single pairwise comparison.
    Returns the winning label (label_first or label_second) or None on failure.
    """
    from openai import OpenAI
    client = OpenAI(
        api_key=model_cfg["api_key"],
        base_url=model_cfg["api_url"],
        timeout=TIMEOUT,
    )

    prompt = build_pair_prompt(source, label_first, text_first, label_second, text_second)

    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=model_cfg["model_id"],
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt},
                ],
                max_tokens=model_cfg["max_tokens"],
                temperature=model_cfg["temperature"],
            )
            content = _extract_content(resp).upper()
            # Extract single letter that is one of the two options
            match = re.search(r"\b([A-E])\b", content)
            if match and match.group(1) in (label_first, label_second):
                return match.group(1)
            # Try last character (some models just output "A" or "B")
            for ch in reversed(content):
                if ch in (label_first, label_second):
                    return ch
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
    return None


def evaluate_pair_with_debiasing(
    source: str,
    label_x: str, text_x: str,
    label_y: str, text_y: str,
    model_cfg: dict,
) -> dict:
    """
    Evaluate pair (X, Y) with position-swap majority voting.

    Returns:
      votes_x, votes_y: raw vote counts
      winner: label with majority or None (persistent tie)
      rounds: number of rounds needed
      bias_detected: True if round 1 was a tie (position bias suspected)
      calls: list of (order, result) tuples
    """
    votes = {label_x: 0, label_y: 0}
    calls = []

    for round_idx in range(MAX_ROUNDS):
        # Forward: X first
        w_forward = call_pair(source, label_x, text_x, label_y, text_y, model_cfg)
        if w_forward:
            votes[w_forward] += 1
            calls.append(("forward", w_forward))

        # Reversed: Y first
        w_reversed = call_pair(source, label_y, text_y, label_x, text_x, model_cfg)
        if w_reversed:
            votes[w_reversed] += 1
            calls.append(("reversed", w_reversed))

        total = votes[label_x] + votes[label_y]
        if total == 0:
            break

        # Check for majority from even total
        majority_threshold = total // 2 + 1
        if votes[label_x] >= majority_threshold or votes[label_y] >= majority_threshold:
            break   # Clear majority — stop early

    total = votes[label_x] + votes[label_y]
    winner = None
    if total > 0:
        if votes[label_x] > votes[label_y]:
            winner = label_x
        elif votes[label_y] > votes[label_x]:
            winner = label_y
        # else: persistent tie → winner = None

    # Position bias: check if forward and reversed disagreed in round 1
    bias_detected = False
    if len(calls) >= 2:
        r1_forward  = calls[0][1] if calls[0][0] == "forward"  else None
        r1_reversed = calls[1][1] if calls[1][0] == "reversed" else None
        bias_detected = (r1_forward is not None and r1_reversed is not None
                         and r1_forward != r1_reversed)

    # Naive winner (forward only, round 1)
    naive_winner = calls[0][1] if calls else None

    return {
        "votes_x": votes[label_x],
        "votes_y": votes[label_y],
        "winner":  winner,
        "naive_winner": naive_winner,
        "rounds":  len(calls) // 2,
        "bias_detected": bias_detected,
        "calls":   calls,
    }


# ── Data loading ───────────────────────────────────────────────────────────────

def load_scenario(path):
    with open(path) as f: data = json.load(f)
    return data["results"] if isinstance(data, dict) else data

def load_top100(path):
    with open(path) as f: return json.load(f)

def build_source_map(top100):
    return {f"Source {i+1}": item["content"] for i, item in enumerate(top100)}

def build_items(results, source_map):
    items, seen = {}, set()
    for r in results:
        if r.get("type") != "ranking": continue
        iid, fid = r["item_id"], r["feature_id"]
        if iid not in items:
            items[iid] = {"source_text": source_map.get(r["item_subject"], ""),
                          "features": []}
        if fid not in seen:
            seen.add(fid)
            items[iid]["features"].append({"feature_id": fid, "content": r["feature_content"]})
    return items

def compute_human_quality(results, raters):
    scores = defaultdict(list)
    for r in results:
        if r.get("type") != "ranking" or r.get("username") not in raters: continue
        b, rv = r.get("bucket"), r.get("ranking_value")
        if b not in BUCKET_ORDER or rv is None: continue
        scores[r["feature_id"]].append(MAX_FULL_RANK - (BUCKET_ORDER[b] * 10 + rv))
    return {fid: {"human_quality": statistics.mean(s), "n": len(s)} for fid, s in scores.items()}

_save_lock = threading.Lock()

def save(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f: json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def evaluate_pair_naive(
    source: str,
    label_x: str, text_x: str,
    label_y: str, text_y: str,
    model_cfg: dict,
) -> dict:
    """Single forward call only — no debiasing. Fast and sufficient for ρ estimation."""
    winner = call_pair(source, label_x, text_x, label_y, text_y, model_cfg)
    return {
        "votes_x":      1 if winner == label_x else 0,
        "votes_y":      1 if winner == label_y else 0,
        "winner":       winner,   # same as naive (no swap)
        "naive_winner": winner,
        "rounds":       1,
        "bias_detected": False,   # not measured in naive mode
        "calls":        [("forward", winner)] if winner else [],
    }


def run_parallel(item_ids, items, cfg, stored, out_file, naive_only, n_workers):
    """Submit all pairs of all items to the thread pool; save atomically after each item."""

    # Build work list (skip already stored items)
    work = []  # (item_id, pair_key, lx, ly, label_map, label_to_txt, source)
    for item_id in item_ids:
        if str(item_id) in stored:
            continue
        item   = items[item_id]
        feats  = item["features"]
        source = item["source_text"]
        if len(feats) < 2 or not source:
            continue
        rng      = random.Random(RANDOM_SEED + item_id)
        shuffled = feats.copy(); rng.shuffle(shuffled)
        n        = min(len(shuffled), len(LETTERS))
        lmap     = {LETTERS[i]: shuffled[i]["feature_id"] for i in range(n)}
        ltxt     = {LETTERS[i]: shuffled[i]["content"]    for i in range(n)}
        for lx, ly in combinations(sorted(lmap.keys()), 2):
            fid_x, fid_y = lmap[lx], lmap[ly]
            work.append((item_id, f"{fid_x}:{fid_y}", lx, ly, lmap, ltxt, source))

    if not work:
        return

    # Per-item accumulators and expected pair count
    pending        = defaultdict(dict)   # item_id -> {pair_key: result}
    pairs_per_item = defaultdict(int)
    for item_id, *_ in work:
        pairs_per_item[item_id] += 1

    eval_fn = evaluate_pair_naive if naive_only else evaluate_pair_with_debiasing

    def _run(task):
        item_id, pair_key, lx, ly, lmap, ltxt, source = task
        pr = eval_fn(source, lx, ltxt[lx], ly, ltxt[ly], cfg)
        pr["label_map"] = {lx: lmap[lx], ly: lmap[ly]}
        return item_id, pair_key, pr

    mode = "naiv" if naive_only else "debiaset"
    print(f"[INFO] {len(work)} Paare | {n_workers} Worker | Modus: {mode}")

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(_run, task): task for task in work}
        with tqdm(total=len(futures), desc=cfg["short"]) as pbar:
            for future in as_completed(futures):
                try:
                    item_id, pair_key, pr = future.result()
                except Exception as e:
                    tqdm.write(f"[WARN] Pair failed: {e}")
                    pbar.update(1)
                    continue

                with _save_lock:
                    pending[item_id][pair_key] = pr
                    # Persist as soon as all pairs of an item are collected
                    if len(pending[item_id]) >= pairs_per_item[item_id]:
                        stored[str(item_id)] = dict(pending[item_id])
                        save(stored, out_file)
                        tqdm.write(f"  [saved] item {item_id} ({len(stored)} items total)")

                pbar.update(1)


# ── Spearman ρ from win-rates ──────────────────────────────────────────────────

def win_rates_to_spearman(
    item_pair_results: dict,
    items: dict,
    human_quality: dict,
    use_debiased: bool,
) -> list[float]:
    """Compute per-item Spearman ρ using debiased or naive winners."""
    rhos = []
    for item_id_str, pair_results in item_pair_results.items():
        item_id = int(item_id_str)
        if item_id not in items: continue
        features = items[item_id]["features"]

        # Count wins per feature
        wins = defaultdict(int)
        for pair_key, pr in pair_results.items():
            w = pr["winner"] if use_debiased else pr["naive_winner"]
            if w is None: continue
            fid_a, fid_b = map(int, pair_key.split(":"))
            label_map = pr["label_map"]
            for label, fid in label_map.items():
                if label == w:
                    wins[fid] += 1
                    break

        n_opponents = len(features) - 1
        if n_opponents <= 0: continue

        fids_in_item = {f["feature_id"] for f in features}
        judge_vals, human_vals = [], []
        for fid in fids_in_item:
            if fid not in human_quality: continue
            judge_vals.append(wins.get(fid, 0) / n_opponents)
            human_vals.append(human_quality[fid]["human_quality"])

        if len(judge_vals) >= 3:
            try:
                rho, _ = spearmanr(judge_vals, human_vals)
                if not pd.isna(rho): rhos.append(float(rho))
            except Exception: pass

    return rhos


# ── Per-model analysis ─────────────────────────────────────────────────────────

def analyze(stored: dict, items: dict, human_quality: dict, n_items: int) -> dict:
    """Return analysis dict for a model's stored results."""
    item_ids_in_stored = {int(k) for k in stored}

    total_pairs = bias_pairs = pos1_wins = pos2_wins = 0
    rounds_list = []
    rounds_dist = defaultdict(int)

    for item_id_str, pair_results in stored.items():
        for pr in pair_results.values():
            total_pairs += 1
            if pr["bias_detected"]: bias_pairs += 1
            rounds_list.append(pr["rounds"])
            rounds_dist[pr["rounds"]] += 1
            lx = list(pr["label_map"].keys())[0]
            for order, winner in pr["calls"]:
                if order == "forward":
                    if winner == lx: pos1_wins += 1
                    else:            pos2_wins += 1

    rhos_naive    = win_rates_to_spearman(stored, items, human_quality, use_debiased=False)
    rhos_debiased = win_rates_to_spearman(stored, items, human_quality, use_debiased=True)

    def _fmt(rhos):
        if not rhos: return "N/A"
        m = statistics.mean(rhos)
        s = statistics.stdev(rhos) if len(rhos) > 1 else 0.0
        return f"{m:+.3f} ±{s:.3f}  (n={len(rhos)})"

    return {
        "total_pairs": total_pairs,
        "bias_pairs":  bias_pairs,
        "bias_rate":   100 * bias_pairs / max(total_pairs, 1),
        "pos1_pct":    100 * pos1_wins / max(pos1_wins + pos2_wins, 1),
        "pos2_pct":    100 * pos2_wins / max(pos1_wins + pos2_wins, 1),
        "avg_rounds":  statistics.mean(rounds_list) if rounds_list else 0,
        "rounds_dist": dict(rounds_dist),
        "rho_naive_fmt":    _fmt(rhos_naive),
        "rho_debiased_fmt": _fmt(rhos_debiased),
        "rho_naive_mean":    statistics.mean(rhos_naive)    if rhos_naive    else None,
        "rho_debiased_mean": statistics.mean(rhos_debiased) if rhos_debiased else None,
        "n_naive":    len(rhos_naive),
        "n_debiased": len(rhos_debiased),
    }

def print_analysis(a: dict, model_short: str):
    print(f"\n─── {model_short} — Position Bias ──────────────────────────────")
    print(f"  Paare gesamt:          {a['total_pairs']}")
    print(f"  Paare mit Bias (R1):   {a['bias_pairs']:3d}  ({a['bias_rate']:.1f}%)")
    print(f"  Ø Runden/Paar:         {a['avg_rounds']:.2f}")
    print(f"  Position-1-Favorit:    {a['pos1_pct']:.1f}%")
    print(f"  Position-2-Favorit:    {a['pos2_pct']:.1f}%")
    print(f"\n  Naiv (1 Forward-Call): {a['rho_naive_fmt']}")
    print(f"  Debiaset (Mehrheitsv): {a['rho_debiased_fmt']}")
    print(f"\n  Runden-Verteilung:")
    for r in sorted(a["rounds_dist"]):
        n = a["rounds_dist"][r]
        pct = 100 * n / max(a["total_pairs"], 1)
        print(f"    {r} Runde(n): {n:4d} Paare  ({pct:.1f}%)")


# ── Combined markdown report ───────────────────────────────────────────────────

def save_combined_report(analyses: dict):
    """Write combined markdown comparing all tested models."""
    lines = ["# Position Bias Test: LLM-Judge-Vergleich\n"]
    lines.append(f"Methode: Paarweises Vergleich, forward + reversed, Mehrheitsvoting (max {MAX_ROUNDS} Runden)\n")

    # Summary table
    rows = []
    for key, (short, a) in analyses.items():
        rows.append({
            "Modell": short,
            "Bias-Rate": f"{a['bias_rate']:.1f}%",
            "Position-1-Favorit": f"{a['pos1_pct']:.1f}%",
            "Ø Runden": f"{a['avg_rounds']:.2f}",
            "ρ naiv": a["rho_naive_fmt"],
            "ρ debiaset": a["rho_debiased_fmt"],
        })
    lines.append("## Zusammenfassung\n")
    lines.append(tabulate(pd.DataFrame(rows), headers="keys", tablefmt="pipe", showindex=False))
    lines.append("\n")

    # Per-model detail
    for key, (short, a) in analyses.items():
        lines.append(f"\n## {short}\n")
        detail_rows = [
            {"Kennzahl": "Paare gesamt",               "Wert": str(a["total_pairs"])},
            {"Kennzahl": "Paare mit Bias (R1)",         "Wert": f"{a['bias_pairs']} ({a['bias_rate']:.1f}%)"},
            {"Kennzahl": "Position-1-Favorit",          "Wert": f"{a['pos1_pct']:.1f}%"},
            {"Kennzahl": "Position-2-Favorit",          "Wert": f"{a['pos2_pct']:.1f}%"},
            {"Kennzahl": "Ø Runden pro Paar",           "Wert": f"{a['avg_rounds']:.2f}"},
            {"Kennzahl": "Spearman ρ naiv",             "Wert": a["rho_naive_fmt"]},
            {"Kennzahl": "Spearman ρ debiaset",         "Wert": a["rho_debiased_fmt"]},
        ]
        lines.append(tabulate(pd.DataFrame(detail_rows), headers="keys", tablefmt="pipe", showindex=False))
        lines.append("\n")
        # Rounds dist
        rd_rows = [{"Runden": r, "Paare": n, "%": f"{100*n/max(a['total_pairs'],1):.1f}%"}
                   for r, n in sorted(a["rounds_dist"].items())]
        if rd_rows:
            lines.append("**Runden-Verteilung:**\n")
            lines.append(tabulate(pd.DataFrame(rd_rows), headers="keys", tablefmt="pipe", showindex=False))
            lines.append("\n")

    lines.append("\n## Interpretation\n")
    lines.append("- **Bias-Rate**: Anteil der Paare, bei denen die Reihenfolge das Ergebnis in Runde 1 verändert\n")
    lines.append("- **Position-Favorit**: Systematischer Bias — weit von 50% deutet auf strukturellen Positions-Bias hin\n")
    lines.append("- **Persistent Tie (max Runden)**: Bei `temperature=0.0` garantierter Deadlock für biased pairs\n")
    lines.append("- **Debias-Effekt**: Majority Voting hilft nur wenn Round-1-Einigkeit besteht (unbiased pairs)\n")

    out = REPORT_DIR / "position_bias_test.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[OK] Combined report → {out}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Position bias test for pairwise LLM judges")
    parser.add_argument("--model", choices=list(MODEL_REGISTRY.keys()),
                        help="Model key to run (mistral32 / magistral / gpt120b)")
    parser.add_argument("--items", type=int, default=20, help="Items to test (default 20)")
    parser.add_argument("--parallel", type=int, default=1,
                        help="Number of parallel API workers (default 1 = sequential)")
    parser.add_argument("--naive-only", action="store_true",
                        help="Single forward call per pair — no debiasing swap (faster, use for ρ scaling)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report-only", action="store_true",
                        help="Skip API calls, just regenerate report from saved files")
    args = parser.parse_args()

    print("=" * 60)
    print("Script 08: Position bias test")
    print("=" * 60)

    if not RULES_TEXT:
        print("[ERROR] Could not load rules."); sys.exit(1)

    results     = load_scenario(SCENARIO_FILE)
    top100      = load_top100(TOP100_FILE)
    items       = build_items(results, build_source_map(top100))
    hq          = compute_human_quality(results, DEFAULT_RATERS)
    item_ids    = sorted(items.keys())[:args.items]

    # Decide which models to run
    if args.model:
        run_keys = [args.model]
    else:
        run_keys = list(MODEL_REGISTRY.keys())

    all_analyses = {}  # key → (short_name, analysis_dict)

    for model_key in run_keys:
        cfg   = MODEL_REGISTRY[model_key]
        short = cfg["short"]
        suffix   = "_naive" if args.naive_only else ""
        out_file = SCORES_DIR / f"position_bias_{model_key}{suffix}.json"

        print(f"\n{'='*60}")
        print(f"Model: {short}  ({cfg['model_id']})")
        print(f"  thinking={cfg['thinking']}  max_tokens={cfg['max_tokens']}  temp={cfg['temperature']}")
        n_calls = len(item_ids) * 10 * (1 if args.naive_only else 2)
        print(f"  Items: {len(item_ids)} | Pairs/item: 10 | Calls: ~{n_calls} | Workers: {args.parallel}")

        stored: dict = {}
        if (args.resume or args.report_only) and out_file.exists():
            with open(out_file) as f: stored = json.load(f)
            print(f"[INFO] Loaded {len(stored)} items from {out_file.name}")

        if not args.report_only:
            if args.parallel > 1:
                run_parallel(item_ids, items, cfg, stored, out_file,
                             naive_only=args.naive_only, n_workers=args.parallel)
            else:
                # Sequential fallback (original behaviour)
                for item_id in tqdm(item_ids, desc=short):
                    if str(item_id) in stored:
                        continue
                    item   = items[item_id]
                    feats  = item["features"]
                    source = item["source_text"]
                    if len(feats) < 2 or not source: continue

                    rng      = random.Random(RANDOM_SEED + item_id)
                    shuffled = feats.copy(); rng.shuffle(shuffled)
                    n        = min(len(shuffled), len(LETTERS))
                    label_map    = {LETTERS[i]: shuffled[i]["feature_id"] for i in range(n)}
                    label_to_txt = {LETTERS[i]: shuffled[i]["content"]    for i in range(n)}

                    pairs        = list(combinations(sorted(label_map.keys()), 2))
                    item_results = {}
                    eval_fn      = evaluate_pair_naive if args.naive_only else evaluate_pair_with_debiasing

                    for lx, ly in tqdm(pairs, desc=f"  Item {item_id}", leave=False):
                        pr = eval_fn(source, lx, label_to_txt[lx], ly, label_to_txt[ly], cfg)
                        fid_x, fid_y = label_map[lx], label_map[ly]
                        pr["label_map"] = {lx: fid_x, ly: fid_y}
                        item_results[f"{fid_x}:{fid_y}"] = pr
                        status = "BIAS" if pr["bias_detected"] else "  OK"
                        tqdm.write(
                            f"    [{status}] {lx}vs{ly} → "
                            f"naive={pr['naive_winner']} debiased={pr['winner']} "
                            f"rounds={pr['rounds']} votes={pr['votes_x']}-{pr['votes_y']}"
                        )
                    stored[str(item_id)] = item_results
                    save(stored, out_file)

        if stored:
            a = analyze(stored, items, hq, len(item_ids))
            print_analysis(a, short)
            all_analyses[model_key] = (short, a)

    # Combined report (only if we have ≥1 model with results)
    if all_analyses:
        save_combined_report(all_analyses)

    print("\n[DONE]")


if __name__ == "__main__":
    main()
