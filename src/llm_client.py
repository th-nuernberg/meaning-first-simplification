"""Gemeinsamer OpenAI-kompatibler LLM-Client mit IONOS/Cluster-Routing.

Wird von Kritikern, Aktor und Judge-Duellen verwendet.
"""
from __future__ import annotations

import os
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

CLUSTER_URL = os.getenv("CLUSTER_URL", "https://cluster.example.org/llmproxy/v1")
CLUSTER_KEY = os.getenv("CLUSTER_API_KEY", "")
IONOS_URL = os.getenv("IONOS_BASE_URL", "https://openai.inference.de-txl.ionos.com/v1")
IONOS_KEY = os.getenv("IONOS_API_KEY", "")

IONOS_MODELS = {
    "openai/gpt-oss-120b",
    "meta-llama/Llama-3.3-70B-Instruct",
}

# Modelle, deren Output ggf. in reasoning_content landet bzw. deren
# Denkspur gegen max_tokens zaehlt (Budget wird auf >=4096 angehoben)
THINKING_MODELS = {
    "openai/gpt-oss-120b",
    "mistralai/Magistral-Small-2509",
    "Qwen/Qwen3.6-35B-A3B-FP8",
    "Qwen/Qwen3.6-35B-A3B-NVFP4",
}

_clients: dict[str, OpenAI] = {}


def get_client(model_id: str) -> OpenAI:
    provider = "ionos" if model_id in IONOS_MODELS else "cluster"
    if provider not in _clients:
        if provider == "ionos":
            _clients[provider] = OpenAI(base_url=IONOS_URL, api_key=IONOS_KEY, timeout=120)
        else:
            _clients[provider] = OpenAI(base_url=CLUSTER_URL, api_key=CLUSTER_KEY, timeout=120)
    return _clients[provider]


def extract_content(response) -> str | None:
    msg = response.choices[0].message
    if msg.content:
        return msg.content.strip() or None
    raw = response.choices[0].model_dump()
    rc = raw.get("message", {}).get("reasoning_content")
    return (str(rc).strip() or None) if rc else None


def chat(model_id: str, system: str, user: str, max_tokens: int = 2048,
         temperature: float = 0.0, retries: int = 3) -> str | None:
    """Ein Chat-Call mit Retry und Backoff. Gibt Content-String oder None zurück."""
    client = get_client(model_id)
    if model_id in THINKING_MODELS:
        max_tokens = max(max_tokens, 4096)
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=model_id,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            content = extract_content(r)
            if content:
                return content
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return None
