#!/usr/bin/env python
"""DPO auf dem SFT-Adapter: Präferenzpaare aus dem Critic-Loop.

Trainingsdaten: outputs/training/dpo_pairs.jsonl
  {"source": ..., "chosen": <finale Revision>, "rejected": <Erstentwurf>}
  (judge-verifiziert: nur Paare, bei denen GPT-OSS-120B die Revision bevorzugt)
"""
import argparse
import json
from pathlib import Path

import sys

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoTokenizer, BitsAndBytesConfig
from transformers.trainer_utils import get_last_checkpoint
from trl import DPOConfig, DPOTrainer

sys.path.insert(0, str(Path(__file__).parent))
_sft = __import__("12_train_sft")
load_base_model = _sft.load_base_model
TARGET_MODULES = _sft.TARGET_MODULES
_DEFAULT_TARGETS = _sft._DEFAULT_TARGETS

# English (reference; German below is what runs):
#   You are an expert in Easy Language (plain German) and simplify psychosocial
#   counselling texts according to the 16 simplification rules.
SYSTEM = ("Du bist Experte für Einfache Sprache und vereinfachst psychosoziale "
          "Beratungstexte nach den 16 Vereinfachungsregeln.")


def build_dataset(path: str, rules: str) -> Dataset:
    rows = [json.loads(l) for l in open(path)]
    prompts, chosen, rejected = [], [], []
    for r in rows:
        # English (reference; German below is what runs):
        #   {rules}
        #
        #   Simplify the following counselling text according to these 16 rules.
        #   Important: Do not omit any content. Do not add any new content. Do not change the meaning.
        #   Answer ONLY with the simplified text, without explanation.
        #
        #   Original text:
        #   {r['source']}
        prompts.append(
            f"{rules}\n\nVereinfache den folgenden Beratungstext nach diesen "
            f"16 Regeln.\nWichtig: Lasse keine Inhalte weg. Füge keine neuen "
            f"Inhalte hinzu. Verändere nicht die Bedeutung.\nAntworte NUR mit "
            f"dem vereinfachten Text, ohne Erklärung.\n\nOriginaltext:\n{r['source']}")
        chosen.append(r["chosen"])
        rejected.append(r["rejected"])
    return Dataset.from_dict({"prompt": prompts, "chosen": chosen,
                              "rejected": rejected})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--sft-adapter", default="outputs/training/qwen3-4b-es-sft")
    ap.add_argument("--data", default="outputs/training/dpo_pairs.jsonl")
    ap.add_argument("--rules", default="prompts/simplification_simple.md")
    ap.add_argument("--output", default="outputs/training/qwen3-4b-es-dpo")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=int, default=1)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rules = Path(args.rules).read_text()

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model, model_type = load_base_model(args.model, bnb)
    if Path(args.sft_adapter).exists():
        model = PeftModel.from_pretrained(model, args.sft_adapter,
                                          is_trainable=True)
        print(f"[INFO] SFT-Adapter geladen: {args.sft_adapter}")
        peft_config = None
    else:
        print("[WARN] Kein SFT-Adapter — DPO direkt auf Basismodell")
        peft_config = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES.get(model_type, _DEFAULT_TARGETS))

    ds = build_dataset(args.data, rules)
    print(f"[INFO] {len(ds)} Präferenzpaare")

    cfg = DPOConfig(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=16,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        beta=args.beta,
        logging_steps=10,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        bf16=True,
        max_length=3072,
        report_to=[],
    )
    trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds,
                         processing_class=tokenizer, peft_config=peft_config)
    # Preemptible-QoS: nach Requeue vom letzten Checkpoint fortsetzen.
    last_ckpt = get_last_checkpoint(args.output) if Path(args.output).is_dir() else None
    if last_ckpt:
        print(f"[INFO] Setze fort ab {last_ckpt}")
    trainer.train(resume_from_checkpoint=last_ckpt)
    trainer.save_model(args.output)
    print(f"[DONE] Adapter → {args.output}")


if __name__ == "__main__":
    main()
