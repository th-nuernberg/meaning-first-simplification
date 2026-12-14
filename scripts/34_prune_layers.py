#!/usr/bin/env python
"""Script 34: ShortGPT-artiges Depth-Pruning des gemergten Studenten.

Pilot zur Frage "Pruning + Quantisierung fuers Smartphone": misst die
Block-Importance jedes Decoder-Layers (1 - mittlere Kosinus-Aehnlichkeit
zwischen Layer-Ein- und -Ausgabe, ShortGPT) auf Task-Kalibrierdaten
(SFT-Quelltexte im Original-Prompt-Format) und entfernt die N Layer mit
der geringsten Importance. Danach: LoRA-Recovery (12_train_sft.py auf dem
gepruneten Modell) und die normale GGUF-Q4-Pipeline.

Konfig-Anpassung generisch: num_hidden_layers plus jede Listen-Eigenschaft
der Text-Config mit Laenge == alter Layerzahl (z. B. layer_types bei
interleaved Sliding-Window-Attention) wird mitgeprunt; layer_idx der
Attention-Module wird neu durchnummeriert (KV-Cache-Indizierung).
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
load_base_model = __import__("12_train_sft").load_base_model

# English (reference; German below is what runs):
#   You are an expert in Easy Language (plain German) and simplify psychosocial
#   counselling texts according to the 16 simplification rules.
SYSTEM = ("Du bist Experte für Einfache Sprache und vereinfachst psychosoziale "
          "Beratungstexte nach den 16 Vereinfachungsregeln.")

# English (reference; German below is what runs):
#   {rules}
#
#   Simplify the following counselling text according to these 16 rules.
#   Important: Do not omit any content. Do not add any new content. Do not change the meaning.
#   Answer ONLY with the simplified text, without explanation.
#
#   Original text:
#   {source}
TEMPLATE = """{rules}

Vereinfache den folgenden Beratungstext nach diesen 16 Regeln.
Wichtig: Lasse keine Inhalte weg. Füge keine neuen Inhalte hinzu. Verändere nicht die Bedeutung.
Antworte NUR mit dem vereinfachten Text, ohne Erklärung.

Originaltext:
{source}"""


def find_decoder_layers(model) -> tuple[str, torch.nn.ModuleList]:
    """Groesste ModuleList, deren Kinder self_attn besitzen (arch-agnostisch)."""
    best = None
    for name, mod in model.named_modules():
        if (isinstance(mod, torch.nn.ModuleList) and len(mod)
                and hasattr(mod[0], "self_attn")):
            if best is None or len(mod) > len(best[1]):
                best = (name, mod)
    if best is None:
        raise RuntimeError("Keine Decoder-ModuleList mit self_attn gefunden")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="gemergtes Studenten-Modell (Verzeichnis)")
    ap.add_argument("--calib", default="outputs/training/sft_pairs_medium.jsonl")
    ap.add_argument("--rules", default="prompts/simplification_simple.md")
    ap.add_argument("--n-samples", type=int, default=32)
    ap.add_argument("--n-drop", type=int, default=6)
    ap.add_argument("--max-length", type=int, default=1536)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model, model_type = load_base_model(args.model, bnb=None)
    model.eval()
    name, layers = find_decoder_layers(model)
    n_orig = len(layers)
    print(f"[INFO] {model_type}: {n_orig} Decoder-Layer unter '{name}'")

    # --- Block-Importance via Hooks -------------------------------------
    cos_sum = torch.zeros(n_orig, dtype=torch.float64)
    tok_cnt = torch.zeros(n_orig, dtype=torch.float64)
    hooks = []

    def make_hook(idx):
        def hook(module, inputs, output):
            h_in = inputs[0]
            h_out = output[0] if isinstance(output, tuple) else output
            cos = torch.nn.functional.cosine_similarity(
                h_in.float(), h_out.float(), dim=-1)
            cos_sum[idx] += cos.sum().item()
            tok_cnt[idx] += cos.numel()
        return hook

    for i, layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(make_hook(i)))

    rules = Path(args.rules).read_text()
    rows = []
    with open(args.calib) as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= args.n_samples:
                break
    print(f"[INFO] Kalibrierung auf {len(rows)} Task-Prompts")
    with torch.no_grad():
        for k, r in enumerate(rows):
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": TEMPLATE.format(rules=rules, source=r["source"])},
            ]
            inputs = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_dict=True,
                return_tensors="pt", enable_thinking=False,
                truncation=True, max_length=args.max_length).to(model.device)
            model(**inputs)
            if (k + 1) % 8 == 0:
                print(f"  [{k+1}/{len(rows)}]")
    for h in hooks:
        h.remove()

    importance = 1.0 - (cos_sum / tok_cnt.clamp(min=1))   # ShortGPT BI
    order = importance.argsort()                            # aufsteigend
    drop = sorted(order[: args.n_drop].tolist())
    keep = [i for i in range(n_orig) if i not in set(drop)]
    print("[INFO] Block-Importance (1 - cos), aufsteigend:")
    for i in order.tolist():
        mark = "  << DROP" if i in set(drop) else ""
        print(f"  Layer {i:2d}: {importance[i]:.4f}{mark}")

    # --- Prunen ----------------------------------------------------------
    new_list = torch.nn.ModuleList([layers[i] for i in keep])
    for new_idx, layer in enumerate(new_list):
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
            layer.self_attn.layer_idx = new_idx
        if hasattr(layer, "layer_idx"):
            layer.layer_idx = new_idx
    parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
    setattr(parent, name.rsplit(".", 1)[-1], new_list)

    tc = getattr(model.config, "text_config", model.config)
    for key, val in list(tc.to_dict().items()):
        if isinstance(val, list) and len(val) == n_orig:
            setattr(tc, key, [val[i] for i in keep])
            print(f"[INFO] Config-Liste '{key}' mitgeprunt")
    tc.num_hidden_layers = len(keep)
    if hasattr(model.config, "num_hidden_layers") and tc is not model.config:
        model.config.num_hidden_layers = len(keep)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    meta = {"dropped_layers": drop, "n_orig": n_orig,
            "importance": [round(float(x), 5) for x in importance.tolist()],
            "calib": args.calib, "n_samples": len(rows)}
    (out / "prune_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[DONE] {n_orig} → {len(keep)} Layer, entfernt: {drop} → {out}")


if __name__ == "__main__":
    main()
