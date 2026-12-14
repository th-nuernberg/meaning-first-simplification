#!/bin/bash
#SBATCH --job-name=app_sft_qwen4b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=p2
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --qos=gpubasic
#SBATCH --output=logs/app_sft_%j.out
#SBATCH --error=logs/app_sft_%j.err

set -euo pipefail

echo "=================================================================="
echo "the app Einfache-Sprache SFT (Qwen3-4B QLoRA) at $(date)"
echo "Job ID: ${SLURM_JOB_ID:-unknown}"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo 'no gpu detected')"
echo "=================================================================="

module purge 2>/dev/null || true
module load cuda/cuda-12.6 2>/dev/null || true

SUBMIT_DIR="/scratch/user/simplify_es"
SCRATCH_ROOT="${SCRATCH_ROOT:-/nfs/scratch/staff/user}"
CACHE_DIR="${CACHE_DIR:-$SCRATCH_ROOT/.cache}"
CONDA_ENVS_DIRS="${CONDA_ENVS_DIRS:-$SCRATCH_ROOT/.conda_envs}"
CONDA_ENV_DIR="${CONDA_ENV_DIR:-$CONDA_ENVS_DIRS/llm_ft_comparison}"
TMPDIR="${TMPDIR:-$SCRATCH_ROOT/tmp}"

export HF_HOME="${HF_HOME:-$CACHE_DIR/hf}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$CACHE_DIR/datasets}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE_DIR/triton}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export WANDB_MODE=disabled

mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$TRANSFORMERS_CACHE" \
         "$HF_DATASETS_CACHE" "$TRITON_CACHE_DIR" "$TMPDIR"

cd "$SUBMIT_DIR"

export CONDA_PREFIX="$CONDA_ENV_DIR"
export PATH="$CONDA_ENV_DIR/bin:$PATH"
hash -r
export PYTHONPATH="$SUBMIT_DIR:${PYTHONPATH:-}"

echo "Python: $(which python)"
python - <<'PY'
import torch
print(f"Torch: {torch.__version__}  CUDA avail: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("ERROR: no CUDA — refusing to run on CPU.")
print(f"CUDA device: {torch.cuda.get_device_name(0)}")
PY

# ---------------------------------------------------------------------------
# Run config (override via `sbatch --export`)

MODEL="${MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
DATA="${DATA:-outputs/training/sft_pairs.jsonl}"
LR="${LR:-2e-4}"
EPOCHS="${EPOCHS:-2}"
OUTPUT_PATH="${OUTPUT_PATH:-outputs/training/qwen3-4b-es-sft}"

echo "Model:  $MODEL"
echo "Data:   $DATA"
echo "Output: $OUTPUT_PATH"

# ---------------------------------------------------------------------------
ADAPTER="${ADAPTER:-}"
EXTRA_ARGS=()
[ -n "$ADAPTER" ] && EXTRA_ARGS+=(--adapter "$ADAPTER")

python -B scripts/12_train_sft.py \
    --model "$MODEL" \
    --data "$DATA" \
    --lr "$LR" \
    --epochs "$EPOCHS" \
    --output "$OUTPUT_PATH" \
    "${EXTRA_ARGS[@]}"

echo ""
echo "Done at $(date). Output: $OUTPUT_PATH"
