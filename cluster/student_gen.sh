#!/bin/bash
#SBATCH --job-name=app_student_gen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=p2
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --qos=gpubasic
#SBATCH --output=logs/student_gen_%j.out
#SBATCH --error=logs/student_gen_%j.err

set -euo pipefail

echo "=================================================================="
echo "the app Studenten-Modell-Inferenz at $(date)"
echo "Job ID: ${SLURM_JOB_ID:-unknown}"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo 'no gpu detected')"
echo "=================================================================="

module purge 2>/dev/null || true
module load cuda/cuda-12.6 2>/dev/null || true

SUBMIT_DIR="/scratch/user/simplify_es"
SCRATCH_ROOT="${SCRATCH_ROOT:-/nfs/scratch/staff/user}"
CACHE_DIR="${CACHE_DIR:-$SCRATCH_ROOT/.cache}"
CONDA_ENV_DIR="${CONDA_ENV_DIR:-$SCRATCH_ROOT/.conda_envs/llm_ft_comparison}"

export HF_HOME="${HF_HOME:-$CACHE_DIR/hf}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$CACHE_DIR/datasets}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE_DIR/triton}"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled

mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$TRANSFORMERS_CACHE" \
         "$HF_DATASETS_CACHE" "$TRITON_CACHE_DIR"

cd "$SUBMIT_DIR"
export CONDA_PREFIX="$CONDA_ENV_DIR"
export PATH="$CONDA_ENV_DIR/bin:$PATH"
hash -r

python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("ERROR: no CUDA — refusing to run on CPU.")
print(f"CUDA device: {torch.cuda.get_device_name(0)}")
PY

# ---------------------------------------------------------------------------
ADAPTER="${ADAPTER-outputs/training/qwen3-4b-es-dpo}"
TEXTS="${TEXTS:-outputs/eval_texts.jsonl}"
OUTPUT_PATH="${OUTPUT_PATH:-outputs/refine/loop_eval_student-dpo_qwen4b.json}"
MODEL="${MODEL:-Qwen/Qwen3-4B-Instruct-2507}"

echo "Model:   $MODEL"
echo "Adapter: ${ADAPTER:-<none — zero-shot>}"
echo "Texts:   $TEXTS"
echo "Output:  $OUTPUT_PATH"

ADAPTER_ARGS=()
if [ -n "$ADAPTER" ]; then
    ADAPTER_ARGS=(--adapter "$ADAPTER")
fi

# Degenerations-Fallback: pures Greedy; nur Items mit Satz-Schleife werden mit
# no_repeat_ngram_size re-dekodiert (siehe Docstring in 14_student_generate.py).
# FALLBACK_NGRAM=0 = altes Verhalten ohne Fallback.
DECODER_ARGS=(--fallback-ngram "${FALLBACK_NGRAM:-4}"
              --max-new-tokens "${MAX_NEW_TOKENS:-1024}")

python -B scripts/14_student_generate.py \
    --model "$MODEL" \
    "${ADAPTER_ARGS[@]}" \
    --texts "$TEXTS" \
    --output "$OUTPUT_PATH" \
    "${DECODER_ARGS[@]}"

echo ""
echo "Done at $(date). Output: $OUTPUT_PATH"
