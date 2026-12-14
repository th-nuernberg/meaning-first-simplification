"""
Central configuration for the LLM evaluation framework.
All paths, model IDs, and hyperparameters are defined here.
"""

from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "outputs"
GENERATIONS_DIR = DATA_DIR / "generations"
SCORES_DIR = DATA_DIR / "scores"
REPORT_DIR = DATA_DIR / "report"
PROMPTS_DIR = BASE_DIR / "prompts"

EASYLANGUAGE_DIR = BASE_DIR.parent / "easylanguage-ai"
GENERATION_FILES = {
    "Mistral-Small-3.2-24B": EASYLANGUAGE_DIR / "generation_66.json",
    "Magistral-Small-2509": EASYLANGUAGE_DIR / "generation_67.json",
}

# ── LLM Provider ──────────────────────────────────────────────────────────────
LLM_API_KEY = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")  # None → OpenAI default

# Models available for new generation runs
GENERATION_MODELS = {
    "meta-llama/Llama-3.3-70B-Instruct": {
        "slug": "llama_3_3_70b",
        "max_tokens": 1024,
        "temperature": 0.7,
    },
    "mistral-small-latest": {
        "slug": "mistral_small_latest",
        "max_tokens": 1024,
        "temperature": 0.7,
    },
}

# ── HuggingFace Models ────────────────────────────────────────────────────────
# NLI (needs download, ~270MB)
NLI_MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

# Sentence embeddings (cached locally)
SENTENCE_TRANSFORMER_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# German text complexity (cached locally)
COMPLEXITY_MODEL_ID = "MiriUll/distilbert-german-text-complexity"

# BERTScore backbone (cached locally)
BERTSCORE_MODEL_TYPE = "xlm-roberta-base"

# Fluency / perplexity
FLUENCY_MODEL_ID = "dbmdz/german-gpt2"  # fallback to LLM-judge if unavailable

# ── Evaluation Config ─────────────────────────────────────────────────────────
BENCHMARK_N = 100          # texts to evaluate
LLM_JUDGE_N = 20           # spot-check texts for LLM-as-judge (per model)
RANDOM_SEED = 42
NLI_BATCH_SIZE = 16
NLI_ENTAILMENT_THRESHOLD = 0.5  # min prob for entailment label

# Composite score weights (must sum to 1.0)
WEIGHTS = {
    "simplicity": 0.30,
    "meaning": 0.25,
    "fluency": 0.20,
    "faithfulness": 0.25,
}

# LLM-as-Judge prompt (Dimension 4: Faithfulness)
# English (reference; German below is what runs):
#   You are a reviewer for text simplification into Easy Language (plain German).
#
#   Check whether the simplified text contains information that is NOT present in
#   the original text (hallucinations).
#
#   Original text:
#   {source}                        ({source} is a placeholder)
#
#   Simplified text:
#   {simplified}                    ({simplified} is a placeholder)
#
#   Answer exclusively in the following JSON format, without additional
#   explanations (the {{ }} are literal JSON braces, escaped for str.format):
#   {{
#     "hallucination_detected": true,
#     "hallucination_examples": ["Example sentence 1 that was hallucinated"],
#     "faithfulness_rating": 3
#   }}
#
#   Rating scale for faithfulness_rating:
#   5 = fully faithful to the original, no hallucinations
#   4 = mostly faithful, minimal deviations
#   3 = partially faithful, isolated hallucinations
#   2 = clear hallucinations
#   1 = heavily hallucinated, barely faithful to the original
FAITHFULNESS_JUDGE_PROMPT = """\
Du bist ein Gutachter für Textvereinfachung in Einfacher Sprache.

Prüfe, ob der vereinfachte Text Informationen enthält, die NICHT im Originaltext vorhanden sind (Halluzinationen).

Originaltext:
{source}

Vereinfachter Text:
{simplified}

Antworte ausschließlich im folgenden JSON-Format, ohne zusätzliche Erklärungen:
{{
  "hallucination_detected": true,
  "hallucination_examples": ["Beispielsatz 1 der halluziniert wurde"],
  "faithfulness_rating": 3
}}

Bewertungsskala für faithfulness_rating:
5 = vollständig treu zum Original, keine Halluzinationen
4 = überwiegend treu, minimale Abweichungen
3 = teilweise treu, einzelne Halluzinationen
2 = deutliche Halluzinationen
1 = stark halluziniert, kaum noch originalgetreu
"""

# Fluency LLM-judge prompt (fallback when perplexity unavailable)
# English (reference; German below is what runs):
#   You are a reviewer for text simplification into Easy Language (plain German).
#
#   Rate the linguistic fluency and grammatical correctness of the following
#   simplified text.
#
#   Simplified text:
#   {simplified}                    ({simplified} is a placeholder)
#
#   Answer exclusively in the following JSON format
#   (the {{ }} are literal JSON braces, escaped for str.format):
#   {{
#     "fluency_rating": 4,
#     "fluency_issues": ["optional comment on problems"]
#   }}
#
#   Rating scale for fluency_rating:
#   5 = perfectly fluent and grammatically correct
#   4 = very good, minimal unnaturalness
#   3 = understandable, but noticeable shortcomings
#   2 = hard to read, frequent errors
#   1 = incomprehensible or heavily flawed
FLUENCY_JUDGE_PROMPT = """\
Du bist ein Gutachter für Textvereinfachung in Einfacher Sprache.

Bewerte die sprachliche Flüssigkeit und grammatikalische Korrektheit des folgenden vereinfachten Texts.

Vereinfachter Text:
{simplified}

Antworte ausschließlich im folgenden JSON-Format:
{{
  "fluency_rating": 4,
  "fluency_issues": ["optionaler Kommentar zu Problemen"]
}}

Bewertungsskala für fluency_rating:
5 = perfekt flüssig und grammatikalisch korrekt
4 = sehr gut, minimale Unnatürlichkeiten
3 = verständlich, aber merkliche Mängel
2 = schwer zu lesen, häufige Fehler
1 = unverständlich oder stark fehlerhaft
"""
