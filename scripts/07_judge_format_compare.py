"""
Script 07: Compare 3 LLM judge prompt formats on the same item subset.

Formats tested:
  1. ranking  — Full ranking A>C>B>E>D + quality scores 1-10 per text (from script 06)
  2. bucket   — Gut/Mittel/Schlecht + order within bucket (same as human evaluation)
  3. pairwise — All C(5,2)=10 pairs in one batch call → win-rate per feature

All formats use the same 16-rule Einfache-Sprache context and the same items.
Computes Spearman ρ vs. human ground truth for each format × model combination.

Outputs:
  outputs/scores/judge_format_comparison.json   (raw results)
  outputs/report/judge_format_comparison.md     (Spearman ρ comparison table)

Usage:
    poetry run python scripts/07_judge_format_compare.py
    poetry run python scripts/07_judge_format_compare.py --items 10   # Quick test
    poetry run python scripts/07_judge_format_compare.py --resume
    poetry run python scripts/07_judge_format_compare.py --report-only
"""

from __future__ import annotations

import sys
import os
import json
import re
import random
import statistics
import argparse
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from scipy.stats import spearmanr
from tabulate import tabulate
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

from src.config import SCORES_DIR, REPORT_DIR, RANDOM_SEED

# ── File paths ─────────────────────────────────────────────────────────────────

SCENARIO_FILE = Path(__file__).parent.parent / "scenario-177-results.json"
TOP100_FILE = Path(__file__).parent.parent / "easylanguage-ai" / "texte_complexity_top100.json"
PROMPT_FILE = Path(__file__).parent.parent / "prompts" / "simplification_simple.md"
JUDGE_SCORES_FILE = SCORES_DIR / "llm_judge_scores.json"          # script 06 results
COMPARISON_FILE = SCORES_DIR / "judge_format_comparison.json"

# ── API / model constants ──────────────────────────────────────────────────────

IONOS_BASE_URL = os.getenv("IONOS_BASE_URL", "https://openai.inference.de-txl.ionos.com/v1")
IONOS_API_KEY = os.getenv("IONOS_API_KEY", "")
CLUSTER_URL = os.getenv("CLUSTER_URL", "https://cluster.example.org/llmproxy/v1")
CLUSTER_API_KEY = os.getenv("CLUSTER_API_KEY", "")

IONOS_MODELS: set[str] = {"meta-llama/Llama-3.3-70B-Instruct", "openai/gpt-oss-120b"}
THINKING_MODELS: set[str] = {"openai/gpt-oss-120b", "mistralai/Magistral-Small-2509"}

JUDGE_MODELS: list[str] = [
    "meta-llama/Llama-3.3-70B-Instruct",
    "openai/gpt-oss-120b",
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
    "mistralai/Magistral-Small-2509",
    "mistralai/Mistral-Small-4-119B-2603",
]

MODEL_SHORT: dict[str, str] = {
    "meta-llama/Llama-3.3-70B-Instruct": "Llama-3.3-70B",
    "openai/gpt-oss-120b": "GPT-OSS-120B",
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506": "Mistral-Small-3.2",
    "mistralai/Magistral-Small-2509": "Magistral-Small",
    "mistralai/Mistral-Small-4-119B-2603": "Mistral-Small-4",
}

LETTERS = ["A", "B", "C", "D", "E"]
MAX_RETRIES = 3
REQUEST_TIMEOUT = 120
MAX_TOKENS_DEFAULT = 512
MAX_TOKENS_THINKING = 4096

# ── Human quality constants ────────────────────────────────────────────────────

BUCKET_ORDER = {"Gut": 0, "Mittel": 1, "Schlecht": 2}
MAX_FULL_RANK_SCORE = 24
DEFAULT_RATERS = {"rater_1", "rater_2", "rater_3", "rater_4"}

# ── Load rules ─────────────────────────────────────────────────────────────────

def _load_rules_text(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    lines = text.strip().split("\n")
    start = next((i for i, l in enumerate(lines) if l.strip().startswith("1.")), 0)
    end = next(
        (i for i, l in enumerate(lines) if i > start and "Überarbeite den folgenden Text" in l),
        len(lines),
    )
    return "\n".join(lines[start:end]).strip()


RULES_TEXT: str = _load_rules_text(PROMPT_FILE) if PROMPT_FILE.exists() else ""
# English (reference; German below is what runs):
# "You are an expert in Easy Language (plain German) and evaluate texts according
#  to the 16 simplification rules."
SYSTEM_PROMPT = (
    "Du bist Experte für Einfache Sprache und bewertest Texte nach den 16 Vereinfachungsregeln."
)

# ── API client ─────────────────────────────────────────────────────────────────

def _get_client(model_id: str):
    from openai import OpenAI
    if model_id in IONOS_MODELS:
        return OpenAI(api_key=IONOS_API_KEY, base_url=IONOS_BASE_URL, timeout=REQUEST_TIMEOUT)
    return OpenAI(api_key=CLUSTER_API_KEY, base_url=CLUSTER_URL, timeout=REQUEST_TIMEOUT)


def _extract_content(response, model_id: str) -> str | None:
    msg = response.choices[0].message
    if msg.content is not None:
        return msg.content.strip() or None
    raw = response.choices[0].model_dump()
    rc = raw.get("message", {}).get("reasoning_content")
    return str(rc).strip() if rc else None


def _call_model(model_id: str, user_prompt: str) -> str | None:
    """Call model with retry. Returns raw content string or None."""
    client = _get_client(model_id)
    max_tokens = MAX_TOKENS_THINKING if model_id in THINKING_MODELS else MAX_TOKENS_DEFAULT
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=max_tokens,
                temperature=0.1,
            )
            return _extract_content(response, model_id)
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"  [ERR] {model_id.split('/')[-1]}: {str(e)[:80]}")
    return None


# ── Format 1: Ranking (reuse from script 06) ──────────────────────────────────

def load_ranking_scores(
    path: Path,
    item_ids: list[int],
) -> dict[str, dict[str, dict]]:
    """Load ranking format results from llm_judge_scores.json (script 06)."""
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    result: dict[str, dict[str, dict]] = {}
    for model_id, item_results in raw.items():
        result[model_id] = {
            str(iid): item_results.get(str(iid))
            for iid in item_ids
            if str(iid) in item_results
        }
    return result


# ── Format 2: Bucket ──────────────────────────────────────────────────────────

def _bucket_prompt(source_text: str, letter_to_content: dict[str, str]) -> str:
    n = len(letter_to_content)
    texts_section = "\n\n".join(
        f"Text {l}:\n{c}" for l, c in sorted(letter_to_content.items())
    )
    letters_str = ", ".join(sorted(letter_to_content))
    # English (reference; German below is what runs):
    #   Original text:
    #   {source_text}
    #
    #   The 16 rules of Easy Language:
    #   {RULES_TEXT}
    #
    #   Important: Do not omit any content. Do not add any new content. Do not change the meaning.
    #
    #   Sort the {n} simplified texts into quality categories.
    #
    #   {texts_section}
    #
    #   Answer ONLY with this JSON object, with no explanation:
    #   {
    #     "gut": ["C", "A"],       # good
    #     "mittel": ["B"],         # medium
    #     "schlecht": ["E", "D"]   # poor
    #   }
    #
    #   Rules:
    #   - "gut" (good): texts that comply well with the 16 rules (may be empty)
    #   - "mittel" (medium): texts that partly comply with the rules (may be empty)
    #   - "schlecht" (poor): texts that barely comply with the rules (may be empty)
    #   - Order within each category: from best to worst
    #   - All {n} letters ({letters_str}) must appear in exactly one category
    return f"""Originaltext:
{source_text}

Die 16 Regeln der Einfachen Sprache:
{RULES_TEXT}

Wichtig: Lasse keine Inhalte weg. Füge keine neuen Inhalte hinzu. Verändere nicht die Bedeutung.

Ordne die {n} vereinfachten Texte in Qualitätskategorien ein.

{texts_section}

Antworte NUR mit diesem JSON-Objekt, ohne Erklärung:
{{
  "gut": ["C", "A"],
  "mittel": ["B"],
  "schlecht": ["E", "D"]
}}

Regeln:
- "gut": Texte, die die 16 Regeln gut einhalten (leer erlaubt)
- "mittel": Texte, die die Regeln teilweise einhalten (leer erlaubt)
- "schlecht": Texte, die die Regeln kaum einhalten (leer erlaubt)
- Reihenfolge innerhalb jeder Kategorie: vom besten zum schlechtesten
- Alle {n} Buchstaben ({letters_str}) müssen in genau einer Kategorie vorkommen"""


def _parse_bucket_response(content: str, letter_map: dict[str, int]) -> dict | None:
    """Parse bucket response → {feature_id: quality_score}."""
    json_match = re.search(r"\{.*\}", content, re.DOTALL)
    if not json_match:
        return None
    try:
        data = json.loads(json_match.group())
    except json.JSONDecodeError:
        return None

    # Validate: all expected letters present
    expected = set(letter_map.keys())
    assigned = set()
    for cat in ("gut", "mittel", "schlecht"):
        assigned.update(data.get(cat, []))
    if not expected.issubset(assigned):
        return None  # Missing letters — invalid

    # Convert bucket + rank → full_rank_score → quality (same as human GT formula)
    # BUCKET_ORDER: gut=0, mittel=1, schlecht=2
    bucket_map_lower = {"gut": 0, "mittel": 1, "schlecht": 2}
    quality_per_feature: dict[int, float] = {}
    for cat, letters in data.items():
        cat_lower = cat.lower()
        if cat_lower not in bucket_map_lower:
            continue
        bucket_val = bucket_map_lower[cat_lower]
        for rank_idx, letter in enumerate(letters):
            fid = letter_map.get(letter)
            if fid is not None:
                full_rank_score = bucket_val * 10 + rank_idx
                quality = MAX_FULL_RANK_SCORE - full_rank_score
                quality_per_feature[fid] = float(quality)

    return {
        "raw": data,
        "quality_per_feature": {str(k): v for k, v in quality_per_feature.items()},
    }


def evaluate_bucket(
    model_id: str,
    source_text: str,
    letter_map: dict[str, int],
    letter_to_content: dict[str, str],
) -> dict | None:
    prompt = _bucket_prompt(source_text, letter_to_content)
    content = _call_model(model_id, prompt)
    if content is None:
        return None
    return _parse_bucket_response(content, letter_map)


# ── Format 3: Pairwise batch ──────────────────────────────────────────────────

def _pairwise_prompt(source_text: str, letter_to_content: dict[str, str]) -> str:
    letters = sorted(letter_to_content.keys())
    pairs = list(combinations(letters, 2))

    texts_section = "\n\n".join(
        f"Text {l}:\n{c}" for l, c in sorted(letter_to_content.items())
    )

    pairs_list = "\n".join(f'  "{x} vs {y}": "{x} oder {y}"' for x, y in pairs)

    # English (reference; German below is what runs):
    #   Original text:
    #   {source_text}
    #
    #   The 16 rules of Easy Language:
    #   {RULES_TEXT}
    #
    #   Important: Do not omit any content. Do not add any new content. Do not change the meaning.
    #
    #   Compare all pairs of texts and, for each pair, give the letter of the better text.
    #   Better = complies better with the 16 rules of Easy Language.
    #
    #   {texts_section}
    #
    #   Answer ONLY with this JSON object, with no explanation:
    #   {
    #   {pairs_list}
    #   }
    #
    #   For each pair: give ONLY the letter of the better text.
    return f"""Originaltext:
{source_text}

Die 16 Regeln der Einfachen Sprache:
{RULES_TEXT}

Wichtig: Lasse keine Inhalte weg. Füge keine neuen Inhalte hinzu. Verändere nicht die Bedeutung.

Vergleiche alle Textpaare und gib für jedes Paar den Buchstaben des besseren Textes an.
Besser = hält die 16 Regeln der Einfachen Sprache besser ein.

{texts_section}

Antworte NUR mit diesem JSON-Objekt, ohne Erklärung:
{{
{pairs_list}
}}

Für jedes Paar: Gib NUR den Buchstaben des besseren Textes an."""


def _parse_pairwise_response(
    content: str,
    letter_map: dict[str, int],
) -> dict | None:
    """Parse pairwise batch response → win-rate per feature."""
    json_match = re.search(r"\{.*\}", content, re.DOTALL)
    if not json_match:
        return None
    try:
        data = json.loads(json_match.group())
    except json.JSONDecodeError:
        return None

    letters = sorted(letter_map.keys())
    pairs = list(combinations(letters, 2))
    wins: dict[str, int] = {l: 0 for l in letters}

    # Parse pair results — handle various key formats
    for pair_key, winner in data.items():
        # Normalize key: "A vs B" → (A, B)
        parts = re.split(r"\s+vs\s+", pair_key.strip(), flags=re.IGNORECASE)
        if len(parts) != 2:
            continue
        x, y = parts[0].strip().upper(), parts[1].strip().upper()
        winner = str(winner).strip().upper()
        if winner in (x, y):
            wins[winner] = wins.get(winner, 0) + 1

    n_opponents = len(letters) - 1  # max wins per letter
    if n_opponents == 0:
        return None

    # Win-rate ∈ [0, 1] (higher = better)
    win_rate_per_feature: dict[int, float] = {}
    for letter, fid in letter_map.items():
        win_rate_per_feature[fid] = wins.get(letter, 0) / n_opponents

    return {
        "raw": data,
        "wins": wins,
        "quality_per_feature": {
            str(k): v for k, v in win_rate_per_feature.items()
        },
    }


def evaluate_pairwise(
    model_id: str,
    source_text: str,
    letter_map: dict[str, int],
    letter_to_content: dict[str, str],
) -> dict | None:
    prompt = _pairwise_prompt(source_text, letter_to_content)
    content = _call_model(model_id, prompt)
    if content is None:
        return None
    return _parse_pairwise_response(content, letter_map)


# ── Data loading ───────────────────────────────────────────────────────────────

def load_scenario(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["results"] if isinstance(data, dict) else data


def load_top100(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_source_map(top100: list[dict]) -> dict[str, str]:
    return {f"Source {i + 1}": item["content"] for i, item in enumerate(top100)}


def build_items(results: list[dict], source_map: dict[str, str]) -> dict[int, dict]:
    items: dict[int, dict] = {}
    seen: set[int] = set()
    for r in results:
        if r.get("type") != "ranking":
            continue
        item_id = r["item_id"]
        fid = r["feature_id"]
        if item_id not in items:
            items[item_id] = {
                "source_text": source_map.get(r["item_subject"], ""),
                "item_subject": r["item_subject"],
                "features": [],
            }
        if fid not in seen:
            seen.add(fid)
            items[item_id]["features"].append(
                {"feature_id": fid, "content": r["feature_content"]}
            )
    return items


def compute_human_quality(results: list[dict], raters: set[str]) -> dict[int, dict]:
    feature_scores: dict[int, list[float]] = defaultdict(list)
    for r in results:
        if r.get("type") != "ranking" or r.get("username") not in raters:
            continue
        bucket = r.get("bucket")
        rv = r.get("ranking_value")
        if bucket is None or rv is None or bucket not in BUCKET_ORDER:
            continue
        quality = MAX_FULL_RANK_SCORE - (BUCKET_ORDER[bucket] * 10 + rv)
        feature_scores[r["feature_id"]].append(quality)
    return {
        fid: {"human_quality": statistics.mean(scores), "n_raters": len(scores)}
        for fid, scores in feature_scores.items()
    }


# ── Crash-safe persistence ─────────────────────────────────────────────────────

def save_comparison(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


# ── Spearman ρ ────────────────────────────────────────────────────────────────

def compute_rhos_from_format(
    format_scores: dict,       # {model_id: {item_id_str: {quality_per_feature: {fid_str: val}}}}
    human_quality: dict[int, dict],
) -> dict[str, list[float]]:
    """Compute per-item Spearman ρ for each model."""
    result: dict[str, list[float]] = {}
    for model_id, item_results in format_scores.items():
        rhos: list[float] = []
        for item_id_str, item_result in item_results.items():
            if item_result is None:
                continue
            qpf = item_result.get("quality_per_feature", {})
            judge_vals, human_vals = [], []
            for fid_str, q in qpf.items():
                try:
                    fid = int(fid_str)
                except ValueError:
                    continue
                hq = human_quality.get(fid)
                if hq and q is not None:
                    judge_vals.append(float(q))
                    human_vals.append(hq["human_quality"])
            if len(judge_vals) >= 3:
                try:
                    rho, _ = spearmanr(judge_vals, human_vals)
                    if not pd.isna(rho):
                        rhos.append(float(rho))
                except Exception:
                    pass
        result[model_id] = rhos
    return result


# ── Report ─────────────────────────────────────────────────────────────────────

def _rho_cell(rhos: list[float]) -> str:
    if not rhos:
        return "N/A"
    return f"{statistics.mean(rhos):+.3f} ±{statistics.stdev(rhos) if len(rhos) > 1 else 0:.3f}"


def save_report(
    rhos_by_format: dict[str, dict[str, list[float]]],
    n_items: int,
    output_path: Path,
) -> None:
    """Write comparison table: rows=models, cols=formats."""
    formats = ["ranking", "bucket", "pairwise"]
    format_labels = {
        "ranking": "Ranking (1-10 Score)",
        "bucket": "Bucket (Gut/Mittel/Schlecht)",
        "pairwise": "Pairwise (Win-Rate)",
    }

    # Table 1: Mean ρ per model × format
    rows = []
    for model_id in JUDGE_MODELS:
        short = MODEL_SHORT.get(model_id, model_id.split("/")[-1])
        row = {"Modell": short}
        for fmt in formats:
            rhos = rhos_by_format.get(fmt, {}).get(model_id, [])
            row[format_labels[fmt]] = _rho_cell(rhos)
        rows.append(row)

    main_table = tabulate(
        pd.DataFrame(rows), headers="keys", tablefmt="pipe", showindex=False
    )

    # Table 2: Best format per model
    best_rows = []
    for model_id in JUDGE_MODELS:
        short = MODEL_SHORT.get(model_id, model_id.split("/")[-1])
        best_fmt = max(
            formats,
            key=lambda f: statistics.mean(rhos_by_format.get(f, {}).get(model_id, [0])) or -99,
        )
        rhos = rhos_by_format.get(best_fmt, {}).get(model_id, [])
        best_rows.append({
            "Modell": short,
            "Bestes Format": format_labels[best_fmt],
            "Mean ρ": f"{statistics.mean(rhos):+.3f}" if rhos else "N/A",
            "n Items": len(rhos),
        })

    best_table = tabulate(
        pd.DataFrame(best_rows), headers="keys", tablefmt="pipe", showindex=False
    )

    # Average ρ across models per format
    format_avg = []
    for fmt in formats:
        all_rhos = []
        for model_id in JUDGE_MODELS:
            all_rhos.extend(rhos_by_format.get(fmt, {}).get(model_id, []))
        format_avg.append({
            "Format": format_labels[fmt],
            "Avg Mean ρ (alle Modelle)": f"{statistics.mean(all_rhos):+.3f}" if all_rhos else "N/A",
            "n Datenpunkte": len(all_rhos),
        })

    avg_table = tabulate(
        pd.DataFrame(format_avg), headers="keys", tablefmt="pipe", showindex=False
    )

    content = f"""# Vergleich: LLM-Judge Prompt-Formate

## Szenario 177 — Sprachvereinfachung

**Testbedingungen:**
- Items: {n_items} (gleiche Auswahl für alle Formate)
- Modelle: {len(JUDGE_MODELS)} (IONOS + Cluster)
- Human Ground Truth: rater_1, rater_2, rater_3, rater_4

---

## Ergebnisse: Spearman ρ (Judge-Score vs. Human Quality)

*Mean ρ ± Std über {n_items} Items*

{main_table}

---

## Bestes Format pro Modell

{best_table}

---

## Durchschnittliche Korrelation pro Format

{avg_table}

---

## Format-Beschreibungen

| Format | Prompt-Struktur | Score-Ableitung |
|---|---|---|
| **Ranking** | Alle 5 Texte → Rang 1-5 + Score 1-10 | Quality-Score 1-10 direkt |
| **Bucket** | Texte → Gut/Mittel/Schlecht + Rang innerhalb | Gleiche Formel wie Human GT: `24 − (bucket×10 + rang)` |
| **Pairwise** | Alle C(5,2)=10 Paare in einem Call | Win-Rate: Siege / 4 mögliche Gegner (0-1) |

## Methodik
```
Für alle Formate:
  - Gleicher 16-Regeln-Kontext (prompts/simplification_simple.md)
  - Zufällige Buchstaben-Zuweisung pro Item (RANDOM_SEED={RANDOM_SEED} + item_id)
  - Spearman ρ pro Item (5 Features): spearmanr(judge_scores_5, human_quality_5)
  - Aggregiert: mean ρ ± std über {n_items} Items

Bucket-Score-Ableitung:
  full_rank_score = BUCKET_ORDER[bucket]×10 + rang  (identisch mit Human GT)
  quality = 24 − full_rank_score  (höher = besser)

Pairwise-Score:
  win_rate = gewonnene_Vergleiche / (n_texte − 1)  (0 = verliert alle, 1 = gewinnt alle)
```
"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    print(f"[OK] Comparison report → {output_path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare 3 LLM judge formats: ranking vs. bucket vs. pairwise"
    )
    parser.add_argument("--items", type=int, default=20,
                        help="Number of items to evaluate (default: 20)")
    parser.add_argument("--workers", type=int, default=5,
                        help="Parallel workers (default: 5 = one per model)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from existing comparison file")
    parser.add_argument("--report-only", action="store_true",
                        help="Skip API calls, regenerate report from existing data")
    parser.add_argument("--formats", nargs="+", default=["bucket", "pairwise"],
                        choices=["bucket", "pairwise"],
                        help="Formats to run (ranking reused from script 06)")
    args = parser.parse_args()

    print("=" * 60)
    print("Step 07: LLM judge format comparison")
    print("=" * 60)

    if not RULES_TEXT:
        print(f"[ERROR] Could not load rules from {PROMPT_FILE}")
        sys.exit(1)

    # Load data
    for p in (SCENARIO_FILE, TOP100_FILE):
        if not p.exists():
            print(f"[ERROR] {p} not found.")
            sys.exit(1)

    results = load_scenario(SCENARIO_FILE)
    top100 = load_top100(TOP100_FILE)
    source_map = build_source_map(top100)
    items = build_items(results, source_map)
    human_quality = compute_human_quality(results, DEFAULT_RATERS)

    print(f"[INFO] Items: {len(items)} | Using first {args.items} for comparison")
    item_ids = sorted(items.keys())[: args.items]

    # ── Load existing comparison data (or initialize) ──────────────────────────
    comparison: dict = {
        "bucket": {m: {} for m in JUDGE_MODELS},
        "pairwise": {m: {} for m in JUDGE_MODELS},
    }

    if (args.resume or args.report_only) and COMPARISON_FILE.exists():
        with open(COMPARISON_FILE, encoding="utf-8") as f:
            comparison = json.load(f)
        print(f"[INFO] Loaded existing comparison data from {COMPARISON_FILE.name}")

    # ── Load ranking scores from script 06 ────────────────────────────────────
    ranking_scores = load_ranking_scores(JUDGE_SCORES_FILE, item_ids)
    if ranking_scores:
        print(
            f"[INFO] Ranking format: loaded {len(item_ids)} items from "
            f"{JUDGE_SCORES_FILE.name}"
        )
    else:
        print(f"[WARN] No ranking scores found at {JUDGE_SCORES_FILE}. "
              "Run script 06 first for ranking format.")

    if not args.report_only:
        formats_to_run = args.formats
        total_new = len(formats_to_run) * len(item_ids) * len(JUDGE_MODELS)
        print(
            f"[INFO] Formats to run: {formats_to_run} | "
            f"~{total_new} API calls ({len(item_ids)} items × "
            f"{len(JUDGE_MODELS)} models × {len(formats_to_run)} formats)"
        )

        # ── Evaluate each item ───────────────────────────────────────────────
        for item_id in tqdm(item_ids, desc="Items", unit="item"):
            item = items[item_id]
            features = item["features"]

            if len(features) < 2 or not item["source_text"]:
                continue

            # Pre-compute letter assignment (same as script 06, reproducible)
            item_rng = random.Random(RANDOM_SEED + item_id)
            shuffled = features.copy()
            item_rng.shuffle(shuffled)
            n = min(len(shuffled), len(LETTERS))
            letter_map = {LETTERS[i]: shuffled[i]["feature_id"] for i in range(n)}
            letter_to_content = {LETTERS[i]: shuffled[i]["content"] for i in range(n)}

            for fmt in formats_to_run:
                # Skip if all models done for this item+format
                fmt_scores = comparison[fmt]
                if all(str(item_id) in fmt_scores.get(m, {}) for m in JUDGE_MODELS):
                    continue

                with ThreadPoolExecutor(max_workers=args.workers) as executor:
                    futures: dict = {}
                    for model_id in JUDGE_MODELS:
                        if str(item_id) in comparison[fmt].get(model_id, {}):
                            continue
                        if fmt == "bucket":
                            fn = evaluate_bucket
                        else:
                            fn = evaluate_pairwise
                        fut = executor.submit(
                            fn, model_id, item["source_text"], letter_map, letter_to_content
                        )
                        futures[fut] = model_id

                    for fut in as_completed(futures):
                        model_id = futures[fut]
                        short = MODEL_SHORT.get(model_id, model_id)
                        try:
                            res = fut.result()
                            comparison[fmt].setdefault(model_id, {})[str(item_id)] = res
                            status = "OK" if res else "FAIL"
                            tqdm.write(f"  [{status}] {fmt:8s} | Item {item_id} | {short}")
                        except Exception as exc:
                            comparison[fmt].setdefault(model_id, {})[str(item_id)] = None
                            tqdm.write(f"  [ERR] {fmt:8s} | Item {item_id} | {short}: {exc}")

            # Crash-safe save
            save_comparison(comparison, COMPARISON_FILE)

        print(f"\n[INFO] Comparison data saved → {COMPARISON_FILE}")

    # ── Compute Spearman ρ for all formats ────────────────────────────────────
    print("\n[INFO] Computing Spearman ρ across formats...")
    rhos_by_format: dict[str, dict[str, list[float]]] = {}

    # Ranking
    if ranking_scores:
        rhos_by_format["ranking"] = compute_rhos_from_format(ranking_scores, human_quality)

    # Bucket + Pairwise
    for fmt in ("bucket", "pairwise"):
        if comparison.get(fmt):
            rhos_by_format[fmt] = compute_rhos_from_format(comparison[fmt], human_quality)

    # ── Console summary ───────────────────────────────────────────────────────
    fmt_labels = {"ranking": "Ranking", "bucket": "Bucket ", "pairwise": "Pairwise"}
    print("\n─── Spearman ρ Vergleich ─────────────────────────────────────────")
    header = f"{'Modell':<25} " + " ".join(f"{'  '+fmt_labels[f]:>15}" for f in ["ranking", "bucket", "pairwise"] if f in rhos_by_format)
    print(header)
    print("─" * len(header))
    for model_id in JUDGE_MODELS:
        short = MODEL_SHORT.get(model_id, model_id)
        parts = [f"{short:<25}"]
        for fmt in ["ranking", "bucket", "pairwise"]:
            if fmt not in rhos_by_format:
                continue
            rhos = rhos_by_format[fmt].get(model_id, [])
            if rhos:
                parts.append(f"{statistics.mean(rhos):>+15.3f}")
            else:
                parts.append(f"{'N/A':>15}")
        print(" ".join(parts))

    # ── Save report ───────────────────────────────────────────────────────────
    n_items_evaluated = len(item_ids)
    save_report(
        rhos_by_format=rhos_by_format,
        n_items=n_items_evaluated,
        output_path=REPORT_DIR / "judge_format_comparison.md",
    )

    print(f"\n[DONE] Format comparison complete.")
    print(f"       Data → {COMPARISON_FILE}")
    print(f"       Report → {REPORT_DIR / 'judge_format_comparison.md'}")


if __name__ == "__main__":
    main()
