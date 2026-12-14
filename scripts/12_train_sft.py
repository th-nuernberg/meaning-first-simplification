#!/usr/bin/env python
"""QLoRA-SFT: Qwen3-4B-Instruct auf Einfache-Sprache-Trajektorien.

Trainingsdaten: outputs/training/sft_pairs.jsonl
  {"source": <Originaltext>, "target": <final akzeptierte Vereinfachung>}

Standard QLoRA defaults, no hyperparameter sweep: r=16, alpha=32, NF4,
lr 2e-4, 2 epochs (see Supplementary "Training").
"""
import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import (AutoConfig, AutoModelForCausalLM,
                          AutoModelForImageTextToText, AutoTokenizer,
                          BitsAndBytesConfig)
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer

# English (reference; German below is what runs):
#   You are an expert in Easy Language (plain German) and simplify psychosocial
#   counselling texts according to the 16 simplification rules.
SYSTEM = ("Du bist Experte für Einfache Sprache und vereinfachst psychosoziale "
          "Beratungstexte nach den 16 Vereinfachungsregeln.")

_DEFAULT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"]

# Multimodal-Architekturen: LoRA nur auf den Sprachteil.
# qwen3_5: Vision-Namen (qkv, proj, linear_fc*) sind disjunkt von den
#   Text-Namen, aber die Linear-Attention-Layer heissen anders.
# mistral3: Vision-Tower (Pixtral) benutzt DIESELBEN Namen wie der Text-Teil
#   -> Regex, der auf language_model einschraenkt.
TARGET_MODULES = {
    "qwen3_5": _DEFAULT_TARGETS + ["in_proj_qkv", "in_proj_z",
                                   "in_proj_a", "in_proj_b", "out_proj"],
    "mistral3": (r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj"
                 r"|gate_proj|up_proj|down_proj)$"),
}


def load_base_model(model_id: str, bnb) -> tuple:
    """Laedt CausalLM; Multimodal-Wrapper (Qwen3.5, Mistral3/Ministral3)
    brauchen AutoModelForImageTextToText. Gibt (model, model_type) zurueck."""
    cfg = AutoConfig.from_pretrained(model_id)
    kwargs = dict(quantization_config=bnb, device_map="auto",
                  torch_dtype=torch.bfloat16)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except (ValueError, AttributeError):
        print(f"[INFO] {cfg.model_type}: Multimodal-Wrapper, "
              f"lade via AutoModelForImageTextToText")
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    return model, cfg.model_type


def build_dataset(path: str, tokenizer, rules: str) -> Dataset:
    rows = [json.loads(l) for l in open(path)]
    texts = []
    for r in rows:
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content":
                # English (reference; German below is what runs):
                #   {rules}
                #
                #   Simplify the following counselling text according to these 16 rules.
                #   Important: Do not omit any content. Do not add any new content. Do not change the meaning.
                #   Answer ONLY with the simplified text, without explanation.
                #
                #   Original text:
                #   {r['source']}
                f"{rules}\n\nVereinfache den folgenden Beratungstext nach diesen "
                f"16 Regeln.\nWichtig: Lasse keine Inhalte weg. Füge keine neuen "
                f"Inhalte hinzu. Verändere nicht die Bedeutung.\nAntworte NUR mit "
                f"dem vereinfachten Text, ohne Erklärung.\n\nOriginaltext:\n{r['source']}"},
            {"role": "assistant", "content": r["target"]},
        ]
        texts.append(tokenizer.apply_chat_template(messages, tokenize=False))
    return Dataset.from_dict({"text": texts})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--data", default="outputs/training/sft_pairs.jsonl")
    ap.add_argument("--rules", default="prompts/simplification_simple.md")
    ap.add_argument("--output", default="outputs/training/qwen3-4b-es-sft")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--adapter", default=None,
                    help="Bestehenden LoRA-Adapter weitertrainieren "
                         "(statt frisches LoRA auf dem Basismodell)")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rules = Path(args.rules).read_text()

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model, model_type = load_base_model(args.model, bnb)

    if args.adapter and Path(args.adapter).exists():
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter,
                                          is_trainable=True)
        print(f"[INFO] Adapter weitertrainiert: {args.adapter}")
        lora = None
    else:
        lora = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES.get(model_type, _DEFAULT_TARGETS))

    ds = build_dataset(args.data, tokenizer, rules)
    print(f"[INFO] {len(ds)} Trainingsbeispiele")

    cfg = SFTConfig(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        bf16=True,
        max_length=2048,
        report_to=[],
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds,
                         peft_config=lora, processing_class=tokenizer)
    # Preemptible-QoS: nach Requeue vom letzten Checkpoint fortsetzen.
    last_ckpt = get_last_checkpoint(args.output) if Path(args.output).is_dir() else None
    if last_ckpt:
        print(f"[INFO] Setze fort ab {last_ckpt}")
    trainer.train(resume_from_checkpoint=last_ckpt)
    trainer.save_model(args.output)
    print(f"[DONE] Adapter → {args.output}")


if __name__ == "__main__":
    main()
