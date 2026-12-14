#!/bin/bash
#SBATCH --job-name=app_prune_recover
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=p2
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --qos=gpubasic
#SBATCH --output=logs/prune_recover_%j.out
#SBATCH --error=logs/prune_recover_%j.err

# Pruning-Arm des Q4-Pilots:
#   1. ShortGPT-Depth-Pruning des gemergten Studenten (scripts/34_prune_layers.py)
#   2. LoRA-Recovery: QLoRA-SFT auf dem gepruneten Modell (scripts/12_train_sft.py)
# Danach separater Job: cluster/quant_gguf_cluster.sh mit MODEL=<pruned> ADAPTER=<recovery>.

set -euo pipefail

echo "=================================================================="
echo "the app Pruning + Recovery at $(date)"
echo "Job ID: ${SLURM_JOB_ID:-unknown}, Node: $(hostname)"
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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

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

MERGED="${MERGED:-outputs/models/ministral3-3b-es-dpo-medium-merged}"
PRUNED="${PRUNED:-outputs/models/ministral3-3b-pruned6}"
N_DROP="${N_DROP:-6}"
CALIB="${CALIB:-outputs/training/sft_pairs_medium.jsonl}"
RECOVERY_OUT="${RECOVERY_OUT:-outputs/training/ministral3-3b-pruned6-recovery-sft}"
EPOCHS="${EPOCHS:-2}"

# Parallel zum Quant-Job gestartet: auf das fertige Merge-Artefakt warten.
# Fertig-Kriterium: Marker (.merge_done, neue Skriptversion) ODER
# Gewichts-Index + tokenizer.json (32_merge_adapter.py speichert den
# Tokenizer als letztes Artefakt).
merge_ready() {
    [ -f "$MERGED/.merge_done" ] && return 0
    { [ -f "$MERGED/model.safetensors.index.json" ] || ls "$MERGED"/*.safetensors >/dev/null 2>&1; } \
        && [ -f "$MERGED/tokenizer.json" ]
}
for i in $(seq 1 120); do
    merge_ready && break
    [ "$i" = "1" ] && echo "[INFO] warte auf gemergtes Modell: $MERGED …"
    sleep 60
done
if ! merge_ready; then
    echo "[ERROR] Gemergtes Modell nach 120 min nicht da: $MERGED"
    exit 1
fi
echo "[INFO] Merge-Artefakt vorhanden"

# --- 1. Depth-Pruning --------------------------------------------------------
if ls "$PRUNED"/*.safetensors >/dev/null 2>&1; then
    echo "[SKIP] Pruning — $PRUNED existiert"
else
    python -B scripts/34_prune_layers.py \
        --model "$MERGED" --output "$PRUNED" \
        --n-drop "$N_DROP" --calib "$CALIB"
fi

# --- 2. LoRA-Recovery (QLoRA-SFT, Hyperparameter wie Original-Student) ------
python -B scripts/12_train_sft.py \
    --model "$PRUNED" \
    --data "$CALIB" \
    --output "$RECOVERY_OUT" \
    --epochs "$EPOCHS"

echo ""
echo "Done at $(date). Recovery-Adapter: $RECOVERY_OUT"
