#!/usr/bin/env python
"""Merged den LoRA-Adapter des finalen Studenten in das bf16-Basismodell.

Vorstufe der Q4-Quantisierung (GGUF): llama.cpp kann LoRA-Adapter des
Mistral3-Multimodal-Wrappers nicht direkt anwenden, also wird der Adapter
vorab eingerechnet. Laden exakt wie in 14_student_generate.py (bf16,
bnb=None) — merge_and_unload() reproduziert damit die Konfiguration, die
die unquantisierte Referenz (loop_eval_student-dpo-medium_ministral3-3b.json)
erzeugt hat.

Läuft auf dem Cluster (Teil von cluster/quant_gguf_cluster.sh).
"""
import argparse
import sys
from pathlib import Path

from peft import PeftModel
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
load_base_model = __import__("12_train_sft").load_base_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/Ministral-3-3B-Instruct-2512-BF16")
    ap.add_argument("--adapter", default="outputs/training/ministral3-3b-es-dpo-medium")
    ap.add_argument("--output", default="outputs/models/ministral3-3b-es-dpo-medium-merged")
    args = ap.parse_args()

    model, model_type = load_base_model(args.model, bnb=None)
    print(f"[INFO] Base geladen ({model_type}): {args.model}")
    model = PeftModel.from_pretrained(model, args.adapter)
    print(f"[INFO] Adapter: {args.adapter}")
    model = model.merge_and_unload()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    # Tokenizer vom Basismodell — 14_student_generate.py nutzt ebenfalls den
    # Base-Tokenizer, nicht den im Adapter-Verzeichnis gespeicherten.
    AutoTokenizer.from_pretrained(args.model).save_pretrained(out)
    print(f"[DONE] → {out}")


if __name__ == "__main__":
    main()
