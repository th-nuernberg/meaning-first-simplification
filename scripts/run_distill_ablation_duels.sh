#!/bin/bash
# Distillations-Ablations-Duelle (Reviewer-Punkt 7), NACH Abschluss der Cluster-Jobs:
#   181865: Qwen3-4B zero-shot Generierung  -> loop_eval_student-zeroshot_qwen4b.json
#   181864+181866: SFT auf First Drafts + Generierung -> loop_eval_student-sft-firstdraft_qwen4b.json
#
# Aufruf: bash scripts/run_distill_ablation_duels.sh
set -euo pipefail
cd "$(dirname "$0")/.."

REMOTE=cluster:/scratch/user/simplify_es/outputs/refine
scp "$REMOTE/loop_eval_student-zeroshot_qwen4b.json" outputs/refine/
scp "$REMOTE/loop_eval_student-sft-firstdraft_qwen4b.json" outputs/refine/

# 1. Effekt des Fine-Tunings: Qwen zero-shot vs. SFT-Student
poetry run python scripts/10_eval_conditions.py --split eval \
  --a student-zeroshot --b student-sft --actor qwen4b \
  --file-a outputs/refine/loop_eval_student-zeroshot_qwen4b.json \
  --file-b outputs/refine/loop_eval_student-sft_qwen4b.json --parallel 10

# 2. DIE Kern-Ablation: SFT auf First Drafts vs. SFT auf Loop-Finals
#    (isoliert den Beitrag des Refinement-Loops zur Distillation)
poetry run python scripts/10_eval_conditions.py --split eval \
  --a student-sft-firstdraft --b student-sft --actor qwen4b \
  --file-a outputs/refine/loop_eval_student-sft-firstdraft_qwen4b.json \
  --file-b outputs/refine/loop_eval_student-sft_qwen4b.json --parallel 10

# 3. Kontext: Qwen zero-shot vs. 24B zero-shot
poetry run python scripts/10_eval_conditions.py --split eval \
  --a student-zeroshot --b zero-shot --actor mixed \
  --file-a outputs/refine/loop_eval_student-zeroshot_qwen4b.json \
  --file-b outputs/refine/loop_eval_zero-shot_mistral.json --parallel 10
