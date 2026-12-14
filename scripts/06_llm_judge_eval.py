"""
Script 06: Fresh LLM-as-Judge evaluation using the 16 Einfache-Sprache rules.

Runs 6 specified LLMs as judges on scenario-177 simplifications.
Each judge sees: original source text + 16 rules + 5 simplified texts (A–E, randomly
shuffled per item to eliminate position bias).
Returns: rankings (best → worst) and quality scores (1–10) per feature.

Outputs:
  outputs/scores/llm_judge_scores.json     (raw judge results, crash-safe)
  outputs/report/validation_s177_llm06.md  (Spearman ρ vs. human quality)

Models:
  IONOS: meta-llama/Llama-3.3-70B-Instruct, openai/gpt-oss-120b
  Cluster: Mistral-Small-3.2-24B-Instruct-2506, Magistral-Small-2509,
           Mistral-Small-4-119B-2603, Qwen/Qwen3.6-35B-A3B-FP8

Usage:
    poetry run python scripts/06_llm_judge_eval.py
    poetry run python scripts/06_llm_judge_eval.py --items 3      # Quick smoke test
    poetry run python scripts/06_llm_judge_eval.py --workers 3    # Limit parallelism
    poetry run python scripts/06_llm_judge_eval.py --resume       # Resume interrupted run
    poetry run python scripts/06_llm_judge_eval.py --report-only  # Re-run Spearman only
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
JUDGE_SCORES_FILE = SCORES_DIR / "llm_judge_scores.json"

# ── Human quality constants ────────────────────────────────────────────────────

BUCKET_ORDER = {"Gut": 0, "Mittel": 1, "Schlecht": 2}
MAX_FULL_RANK_SCORE = 24  # Schlecht(2)×10 + max ranking_value(4)
DEFAULT_RATERS = {"rater_1", "rater_2", "rater_3", "rater_4"}

# ── API credentials ────────────────────────────────────────────────────────────

IONOS_BASE_URL = os.getenv("IONOS_BASE_URL", "https://openai.inference.de-txl.ionos.com/v1")
IONOS_API_KEY = os.getenv("IONOS_API_KEY", "")
CLUSTER_URL = os.getenv("CLUSTER_URL", "https://cluster.example.org/llmproxy/v1")
CLUSTER_API_KEY = os.getenv("CLUSTER_API_KEY", "")

# Models routed via IONOS
IONOS_MODELS: set[str] = {
    "meta-llama/Llama-3.3-70B-Instruct",
    "openai/gpt-oss-120b",
}

# All judge models (order determines report order)
# Note: Qwen/Qwen3.6-35B-A3B-FP8 is listed in /v1/models but blocked for chat
# completions with the current cluster API key — excluded until access is granted.
JUDGE_MODELS: list[str] = [
    "meta-llama/Llama-3.3-70B-Instruct",
    "openai/gpt-oss-120b",
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
    "mistralai/Magistral-Small-2509",
    "mistralai/Mistral-Small-4-119B-2603",
    "mistralai/Mistral-Medium-3.5-128B",   # Kandidat fuer Judge-Wechsel (16.07.)
]

MODEL_SHORT: dict[str, str] = {
    "meta-llama/Llama-3.3-70B-Instruct": "Llama-3.3-70B",
    "openai/gpt-oss-120b": "GPT-OSS-120B",
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506": "Mistral-Small-3.2",
    "mistralai/Magistral-Small-2509": "Magistral-Small",
    "mistralai/Mistral-Small-4-119B-2603": "Mistral-Small-4",
    "mistralai/Mistral-Medium-3.5-128B": "Mistral-Medium-3.5",
    "Qwen/Qwen3.6-35B-A3B-FP8": "Qwen3.6-35B",  # kept for reference
}

LETTERS = ["A", "B", "C", "D", "E"]
MAX_RETRIES = 3
REQUEST_TIMEOUT = 120  # seconds — reasoning models need more time

# Thinking/reasoning models: content goes into reasoning_content, not content.
# Also need higher max_tokens to allow internal reasoning budget.
THINKING_MODELS: set[str] = {
    "mistralai/Magistral-Small-2509",
    "openai/gpt-oss-120b",
}
MAX_TOKENS_DEFAULT = 512
MAX_TOKENS_THINKING = 4096  # reasoning models need token budget for internal CoT

# ── 16-rule prompt ─────────────────────────────────────────────────────────────

def _load_rules_text(path: Path) -> str:
    """Extract the numbered rules section from the simplification prompt file."""
    text = path.read_text(encoding="utf-8")
    lines = text.strip().split("\n")
    # Find start: first line beginning with "1." (the first numbered rule)
    start = next(
        (i for i, line in enumerate(lines) if line.strip().startswith("1.")), 0
    )
    # Find end: line containing "Überarbeite den folgenden Text" AFTER the rules start
    # (the final instruction paragraph, not the preamble)
    end = next(
        (
            i for i, line in enumerate(lines)
            if i > start and "Überarbeite den folgenden Text" in line
        ),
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


def build_user_prompt(
    source_text: str,
    letter_to_content: dict[str, str],
) -> str:
    """Build the judge prompt for one item."""
    n = len(letter_to_content)
    texts_section = "\n\n".join(
        f"Text {letter}:\n{content}"
        for letter, content in sorted(letter_to_content.items())
    )
    # English (reference; German below is what runs):
    #   Original text:
    #   {source_text}
    #
    #   The 16 rules of Easy Language:
    #   {RULES_TEXT}
    #
    #   Important: Do not omit any content. Do not add any new content. Do not change the meaning.
    #
    #   Rate how well the following simplified texts comply with these 16 rules:
    #
    #   {texts_section}
    #
    #   Answer ONLY with this JSON object, with no explanation before or after:
    #   {
    #     "rankings": ["A", "C", "B", "E", "D"],
    #     "scores": {"A": 8, "B": 5, "C": 9, "D": 4, "E": 3},
    #     "reasoning": "1-2 sentences of justification"
    #   }
    #
    #   rankings: order from best (index 0) to worst simplification.
    #   scores: quality score 1-10 per text (10 = perfect rule compliance).
    #   All {n} letters ({letters}) must appear in rankings and scores.
    return f"""Originaltext:
{source_text}

Die 16 Regeln der Einfachen Sprache:
{RULES_TEXT}

Wichtig: Lasse keine Inhalte weg. Füge keine neuen Inhalte hinzu. Verändere nicht die Bedeutung.

Bewerte, wie gut die folgenden vereinfachten Texte diese 16 Regeln einhalten:

{texts_section}

Antworte NUR mit diesem JSON-Objekt, ohne Erklärung davor oder danach:
{{
  "rankings": ["A", "C", "B", "E", "D"],
  "scores": {{"A": 8, "B": 5, "C": 9, "D": 4, "E": 3}},
  "reasoning": "1-2 Sätze Begründung"
}}

rankings: Reihenfolge von bester (Index 0) zu schlechtester Vereinfachung.
scores: Qualitätsscore 1-10 pro Text (10 = perfekte Regelkonformität).
Alle {n} Buchstaben ({', '.join(sorted(letter_to_content))}) müssen in rankings und scores vorkommen."""


# ── API client ─────────────────────────────────────────────────────────────────

def _get_client(model_id: str):
    """Return an OpenAI-compatible client for the right provider."""
    from openai import OpenAI
    if model_id in IONOS_MODELS:
        return OpenAI(
            api_key=IONOS_API_KEY,
            base_url=IONOS_BASE_URL,
            timeout=REQUEST_TIMEOUT,
        )
    return OpenAI(
        api_key=CLUSTER_API_KEY,
        base_url=CLUSTER_URL,
        timeout=REQUEST_TIMEOUT,
    )


def _extract_content(response, model_id: str) -> str | None:
    """
    Extract text content from a chat completion response.
    Handles thinking/reasoning models that use reasoning_content instead of content.
    """
    msg = response.choices[0].message

    # Standard case: content field is populated
    if msg.content is not None:
        return msg.content.strip() or None

    # Thinking/reasoning models (Magistral-Small, GPT-OSS-120B with CoT):
    # output lands in reasoning_content
    raw = response.choices[0].model_dump()
    rc = raw.get("message", {}).get("reasoning_content")
    if rc:
        return str(rc).strip() or None

    return None


def _call_judge_once(
    model_id: str,
    source_text: str,
    letter_to_content: dict[str, str],
) -> dict | None:
    """Single API call + JSON parse. Returns parsed dict or None."""
    client = _get_client(model_id)
    user_prompt = build_user_prompt(source_text, letter_to_content)

    max_tokens = MAX_TOKENS_THINKING if model_id in THINKING_MODELS else MAX_TOKENS_DEFAULT

    response = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_tokens,
        temperature=0.1,
    )

    content = _extract_content(response, model_id)
    if content is None:
        return None

    # Extract JSON — try greedy match first, then relaxed
    json_match = re.search(r"\{.*\}", content, re.DOTALL)
    if not json_match:
        return None
    data = json.loads(json_match.group())

    if "rankings" not in data or "scores" not in data:
        return None
    return data


def call_judge(
    model_id: str,
    source_text: str,
    letter_to_content: dict[str, str],
) -> dict | None:
    """Call one LLM judge with retry on failure. Returns parsed result or None."""
    short = MODEL_SHORT.get(model_id, model_id.split("/")[-1])
    for attempt in range(MAX_RETRIES):
        try:
            return _call_judge_once(model_id, source_text, letter_to_content)
        except json.JSONDecodeError as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
        except Exception as e:
            msg = str(e)
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"  [FAIL] {short}: {msg[:120]}")
    return None


# ── Item evaluation ────────────────────────────────────────────────────────────

def evaluate_item_model(
    item_id: int,
    model_id: str,
    source_text: str,
    letter_map: dict[str, int],         # {letter → feature_id}
    letter_to_content: dict[str, str],  # {letter → simplified text}
) -> dict | None:
    """Evaluate one (item, model) pair. Returns structured result or None."""
    result = call_judge(model_id, source_text, letter_to_content)
    if result is None:
        return None

    rankings: list[str] = result.get("rankings", [])
    scores: dict[str, float] = result.get("scores", {})

    # Map letters back to feature_ids
    rank_per_feature: dict[int, int] = {}
    quality_per_feature: dict[int, float] = {}

    for rank_idx, letter in enumerate(rankings):
        fid = letter_map.get(letter)
        if fid is not None:
            rank_per_feature[fid] = rank_idx + 1  # 1 = best

    for letter, score_val in scores.items():
        fid = letter_map.get(letter)
        if fid is not None:
            try:
                quality_per_feature[fid] = float(score_val)
            except (TypeError, ValueError):
                pass

    return {
        "feature_ids": list(letter_map.values()),
        "letter_map": letter_map,
        "rankings": rankings,
        "scores": {k: v for k, v in scores.items()},
        "reasoning": result.get("reasoning", ""),
        "rank_per_feature": {str(k): v for k, v in rank_per_feature.items()},
        "quality_per_feature": {str(k): v for k, v in quality_per_feature.items()},
    }


# ── Data loading ───────────────────────────────────────────────────────────────

def load_scenario(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["results"] if isinstance(data, dict) else data


def load_top100(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_source_map(top100: list[dict]) -> dict[str, str]:
    """Map 'Source N' → source text content (1-indexed, top100 is 0-indexed)."""
    return {f"Source {i + 1}": item["content"] for i, item in enumerate(top100)}


def build_items(
    results: list[dict],
    source_map: dict[str, str],
) -> dict[int, dict]:
    """
    Build per-item structure.
    Returns: {item_id: {"source_text": str, "features": [{"feature_id": int, "content": str}]}}
    """
    items: dict[int, dict] = {}
    seen_features: set[int] = set()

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

        if fid not in seen_features:
            seen_features.add(fid)
            items[item_id]["features"].append(
                {"feature_id": fid, "content": r["feature_content"]}
            )

    return items


def compute_human_quality(
    results: list[dict],
    raters: set[str],
) -> dict[int, dict]:
    """Compute per-feature human quality score (same formula as script 05)."""
    feature_scores: dict[int, list[float]] = defaultdict(list)

    for r in results:
        if r.get("type") != "ranking":
            continue
        if r.get("username") not in raters:
            continue
        bucket = r.get("bucket")
        ranking_value = r.get("ranking_value")
        if bucket is None or ranking_value is None or bucket not in BUCKET_ORDER:
            continue

        full_rank_score = BUCKET_ORDER[bucket] * 10 + ranking_value
        quality = MAX_FULL_RANK_SCORE - full_rank_score
        feature_scores[r["feature_id"]].append(quality)

    return {
        fid: {
            "human_quality": statistics.mean(scores),
            "n_raters": len(scores),
        }
        for fid, scores in feature_scores.items()
    }


# ── Crash-safe persistence ─────────────────────────────────────────────────────

def save_scores(scores: dict, path: Path) -> None:
    """Atomically write scores to JSON (write-then-rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(scores, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


# ── Spearman ρ ────────────────────────────────────────────────────────────────

def compute_spearman_rhos(
    scores: dict,
    human_quality: dict[int, dict],
) -> dict[str, list[float]]:
    """
    Compute per-item Spearman ρ for each judge model, using quality scores (1-10).
    Per item: spearmanr(judge_quality_5, human_quality_5).
    """
    result: dict[str, list[float]] = {}

    for model_id, model_results in scores.items():
        rhos: list[float] = []
        for item_id_str, item_result in model_results.items():
            if item_result is None:
                continue
            qpf = item_result.get("quality_per_feature", {})
            judge_vals, human_vals = [], []

            for fid_str, q_score in qpf.items():
                try:
                    fid = int(fid_str)
                except ValueError:
                    continue
                hq = human_quality.get(fid)
                if hq is not None and q_score is not None:
                    judge_vals.append(float(q_score))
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

def save_judge_report(
    rhos: dict[str, list[float]],
    scores: dict,
    output_path: Path,
    n_items: int,
) -> None:
    """Write Markdown report with Spearman ρ table."""
    rows = []
    for model_id in JUDGE_MODELS:
        short = MODEL_SHORT.get(model_id, model_id.split("/")[-1])
        model_rhos = rhos.get(model_id, [])
        n_failed = sum(
            1 for v in scores.get(model_id, {}).values() if v is None
        )
        if not model_rhos:
            rows.append({
                "Modell": short,
                "Richtung": "↑ höherer Score = besser",
                "Mean ρ": "N/A",
                "Std ρ": "N/A",
                "n Items": 0,
                "% positiv": "N/A",
                "Fehler": n_failed,
            })
        else:
            mean_rho = statistics.mean(model_rhos)
            std_rho = statistics.stdev(model_rhos) if len(model_rhos) > 1 else 0.0
            pos_pct = (
                f"{100 * sum(1 for r in model_rhos if r > 0) / len(model_rhos):.0f}%"
            )
            rows.append({
                "Modell": short,
                "Richtung": "↑ höherer Score = besser",
                "Mean ρ": f"{mean_rho:+.3f}",
                "Std ρ": f"{std_rho:.3f}",
                "n Items": len(model_rhos),
                "% positiv": pos_pct,
                "Fehler": n_failed,
            })

    # Sort by mean ρ descending
    rows.sort(
        key=lambda x: float(x["Mean ρ"]) if x["Mean ρ"] != "N/A" else -99,
        reverse=True,
    )

    table = tabulate(
        pd.DataFrame(rows),
        headers="keys",
        tablefmt="pipe",
        showindex=False,
    )

    content = f"""# LLM-as-Judge Evaluation: Regelbasierter Prompt (Schritt 6)

## Szenario 177 — Sprachvereinfachung

**Datenbasis:**
- Items: {n_items} (100 Quelltexte × 5 LLM-Varianten = 500 Features)
- Judge-Modelle: {len(JUDGE_MODELS)} (IONOS + Cluster)
- Rater für Human Consensus: rater_1, rater_2, rater_3, rater_4

---

## Ergebnisse: Spearman ρ (Judge-Score vs. Human Quality)

*Spearman ρ pro Item (5 Features), gemittelt über {n_items} Items*
*Judge-Score: 1-10 Skala (10 = perfekte Regelkonformität)*

{table}

---

## Vergleich mit Schritt 5 (alte Szenario-Daten)

| Quelle | Bester Mean ρ | Modell |
|---|---|---|
| Alte ranking_llm-Daten (Schritt 5) | +0.172 | GPT-OSS-120B |
| Neuer Regel-Prompt (Schritt 6) | {max((float(r["Mean ρ"]) for r in rows if r["Mean ρ"] != "N/A"), default=float("nan")):+.3f} | {next((r["Modell"] for r in rows if r["Mean ρ"] != "N/A"), "N/A")} |

---

## Methodik

```
Judge-Prompt:
  System: "Du bist Experte für Einfache Sprache..."
  User: Originaltext + 16 Regeln (vollständig) + 5 vereinfachte Texte (A-E)
  Zufällige Buchstaben-Zuweisung pro Item (RANDOM_SEED={RANDOM_SEED} + item_id)
  → Reihenfolge-Bias vermieden

Judge Output:
  "rankings": ["A","C",...] (bester → schlechtester)
  "scores": {{"A": 8, ...}} (1-10 Qualitätsscore)

Human Quality Score (Ground Truth):
  full_rank_score = BUCKET_ORDER[bucket]×10 + ranking_value  (niedriger = besser)
  quality = {MAX_FULL_RANK_SCORE} − full_rank_score  (höher = besser, Range 0-{MAX_FULL_RANK_SCORE})
  → gemittelt über rater_1, rater_2, rater_3, rater_4

Spearman ρ:
  Pro Item (5 Features): spearmanr(judge_quality_scores_5, human_quality_scores_5)
  Über Items: mean ρ ± std
```
"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    print(f"[OK] Report → {output_path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run LLM-as-Judge evaluation with explicit 16-rule prompt (Script 06)"
    )
    parser.add_argument(
        "--items", type=int, default=None,
        help="Limit to first N items (for testing, default: all 100)",
    )
    parser.add_argument(
        "--workers", type=int, default=6,
        help="Parallel threads per item batch (default: 6 = one per model)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from existing llm_judge_scores.json",
    )
    parser.add_argument(
        "--report-only", action="store_true",
        help="Skip API calls, only re-compute Spearman ρ from existing scores file",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Step 06: LLM-as-Judge evaluation (rule-based 16-Regeln prompt)")
    print("=" * 60)

    # Validate inputs
    for p in (SCENARIO_FILE, TOP100_FILE, PROMPT_FILE):
        if not p.exists():
            print(f"[ERROR] Required file not found: {p}")
            sys.exit(1)

    if not RULES_TEXT:
        print("[ERROR] Could not load rules from prompt file.")
        sys.exit(1)

    print(f"[INFO] Rules loaded ({len(RULES_TEXT.split(chr(10)))} lines from {PROMPT_FILE.name})")

    # Load data
    print(f"[INFO] Loading {SCENARIO_FILE.name}...")
    results = load_scenario(SCENARIO_FILE)
    top100 = load_top100(TOP100_FILE)
    source_map = build_source_map(top100)
    items = build_items(results, source_map)

    # Human quality (ground truth for Spearman ρ)
    human_quality = compute_human_quality(results, DEFAULT_RATERS)
    print(f"[INFO] Items: {len(items)} | Features with human ratings: {len(human_quality)}")

    # Initialize or resume scores dict
    scores: dict = {m: {} for m in JUDGE_MODELS}

    if args.report_only:
        if not JUDGE_SCORES_FILE.exists():
            print(f"[ERROR] --report-only requires {JUDGE_SCORES_FILE}")
            sys.exit(1)
        with open(JUDGE_SCORES_FILE, encoding="utf-8") as f:
            scores = json.load(f)
        print(f"[INFO] Loaded existing scores from {JUDGE_SCORES_FILE}")
    else:
        if (args.resume or args.report_only) and JUDGE_SCORES_FILE.exists():
            with open(JUDGE_SCORES_FILE, encoding="utf-8") as f:
                existing = json.load(f)
            for m in JUDGE_MODELS:
                scores[m] = existing.get(m, {})
            n_done = min(len(v) for v in scores.values())
            print(f"[INFO] Resuming: ≈{n_done} items already completed per model")

        # Select items to evaluate
        item_ids = sorted(items.keys())
        if args.items:
            item_ids = item_ids[: args.items]
            print(f"[INFO] Limited to first {len(item_ids)} items (--items {args.items})")

        total_calls = len(item_ids) * len(JUDGE_MODELS)
        print(
            f"[INFO] Models: {len(JUDGE_MODELS)} | Items: {len(item_ids)} "
            f"| Total API calls: {total_calls}"
        )
        print(
            f"[INFO] IONOS models: {[MODEL_SHORT[m] for m in JUDGE_MODELS if m in IONOS_MODELS]}"
        )
        print(
            f"[INFO] Cluster models: {[MODEL_SHORT[m] for m in JUDGE_MODELS if m not in IONOS_MODELS]}"
        )

        # ── Evaluation loop ────────────────────────────────────────────────────
        for item_id in tqdm(item_ids, desc="Items", unit="item"):
            item = items[item_id]
            features = item["features"]

            if len(features) < 2:
                print(f"  [SKIP] Item {item_id}: only {len(features)} features")
                continue

            if not item["source_text"]:
                print(f"  [SKIP] Item {item_id}: no source text")
                continue

            # Check if all models already done for this item
            all_done = all(str(item_id) in scores[m] for m in JUDGE_MODELS)
            if all_done:
                continue

            # Pre-compute letter assignment (same for ALL models this item)
            item_rng = random.Random(RANDOM_SEED + item_id)
            shuffled = features.copy()
            item_rng.shuffle(shuffled)
            n_letters = min(len(shuffled), len(LETTERS))
            letter_map: dict[str, int] = {
                LETTERS[i]: shuffled[i]["feature_id"] for i in range(n_letters)
            }
            letter_to_content: dict[str, str] = {
                LETTERS[i]: shuffled[i]["content"] for i in range(n_letters)
            }

            # Submit all pending models for this item in parallel
            futures: dict = {}
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                for model_id in JUDGE_MODELS:
                    if str(item_id) in scores[model_id]:
                        continue  # Already evaluated
                    fut = executor.submit(
                        evaluate_item_model,
                        item_id,
                        model_id,
                        item["source_text"],
                        letter_map,
                        letter_to_content,
                    )
                    futures[fut] = model_id

                for fut in as_completed(futures):
                    model_id = futures[fut]
                    short = MODEL_SHORT.get(model_id, model_id)
                    try:
                        res = fut.result()
                        scores[model_id][str(item_id)] = res
                        status = "OK" if res else "FAIL"
                        tqdm.write(f"  [{status}] Item {item_id} | {short}")
                    except Exception as exc:
                        scores[model_id][str(item_id)] = None
                        tqdm.write(f"  [ERR] Item {item_id} | {short}: {exc}")

            # Crash-safe save after every item
            save_scores(scores, JUDGE_SCORES_FILE)

        print(f"\n[INFO] Raw judge scores saved → {JUDGE_SCORES_FILE}")

    # ── Spearman ρ ─────────────────────────────────────────────────────────────
    print("\n[INFO] Computing Spearman ρ vs. human quality...")
    rhos = compute_spearman_rhos(scores, human_quality)

    # Console summary
    print("\n─── LLM-as-Judge Spearman ρ (regelbasierter Prompt) ──────────")
    print(f"{'Modell':<25} {'Mean ρ':>8} {'Std':>8} {'n':>5} {'Fehler':>7}")
    print("─" * 58)
    for model_id in JUDGE_MODELS:
        short = MODEL_SHORT.get(model_id, model_id)
        model_rhos = rhos.get(model_id, [])
        n_failed = sum(1 for v in scores.get(model_id, {}).values() if v is None)
        if model_rhos:
            mean_rho = statistics.mean(model_rhos)
            std_rho = statistics.stdev(model_rhos) if len(model_rhos) > 1 else 0.0
            print(
                f"{short:<25} {mean_rho:>+8.3f} {std_rho:>8.3f} "
                f"{len(model_rhos):>5} {n_failed:>7}"
            )
        else:
            print(f"{short:<25} {'N/A':>8} {'N/A':>8} {'0':>5} {n_failed:>7}")

    # Save report
    n_items_evaluated = len(
        set(
            item_id
            for m_results in scores.values()
            for item_id in m_results
        )
    )
    save_judge_report(
        rhos=rhos,
        scores=scores,
        output_path=REPORT_DIR / "validation_s177_llm06.md",
        n_items=n_items_evaluated,
    )

    print(f"\n[DONE] {n_items_evaluated} items × {len(JUDGE_MODELS)} models evaluated.")
    print(f"       Scores → {JUDGE_SCORES_FILE}")
    print(f"       Report → {REPORT_DIR / 'validation_s177_llm06.md'}")


if __name__ == "__main__":
    main()
