#!/usr/bin/env python
"""Normalisiert Tensor-Namen eines resaved Mistral3-Checkpoints.

transformers 5.5 speichert Mistral3ForConditionalGeneration mit einem
zusaetzlichen Top-Level-Praefix 'model.' (model.language_model.…,
model.vision_tower.…), das Original-Repo von Mistral nicht
(language_model.…, vision_tower.…). llama.cpp's convert_hf_to_gguf
erwartet das Original-Schema und bricht sonst mit
"Can not map tensor 'model.model.embed_tokens.weight'" ab.

Dieses Skript strippt das fuehrende 'model.' in allen model.safetensors
des Verzeichnisses (in place, mit .bak-Sicherung bis zum Erfolg) und
passt ggf. den weight_map im Index an. Idempotent: ohne 'model.'-Praefix
passiert nichts.
"""
import argparse
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


def fix_file(path: Path) -> bool:
    with safe_open(path, framework="pt") as f:
        keys = list(f.keys())
        if not any(k.startswith("model.") for k in keys):
            print(f"[SKIP] {path.name}: Keys bereits im Original-Schema")
            return False
        tensors = {}
        for k in keys:
            nk = k[len("model."):] if k.startswith("model.") else k
            tensors[nk] = f.get_tensor(k)
    bak = path.with_suffix(path.suffix + ".bak")
    path.rename(bak)
    save_file(tensors, path, metadata={"format": "pt"})
    bak.unlink()
    print(f"[OK] {path.name}: {len(tensors)} Tensoren umbenannt")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    d = Path(args.dir)

    changed = False
    for st in sorted(d.glob("*.safetensors")):
        changed |= fix_file(st)

    idx = d / "model.safetensors.index.json"
    if idx.exists():
        data = json.loads(idx.read_text())
        wm = data.get("weight_map", {})
        if any(k.startswith("model.") for k in wm):
            data["weight_map"] = {
                (k[len("model."):] if k.startswith("model.") else k): v
                for k, v in wm.items()}
            idx.write_text(json.dumps(data, indent=1))
            print("[OK] weight_map im Index angepasst")

    print(f"[DONE] {d} {'(geaendert)' if changed else '(unveraendert)'}")


if __name__ == "__main__":
    main()
