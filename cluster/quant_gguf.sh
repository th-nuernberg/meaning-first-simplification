#!/bin/bash
#SBATCH --job-name=app_quant_q4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=p2
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --qos=gpubasic
#SBATCH --output=logs/quant_q4_%j.out
#SBATCH --error=logs/quant_q4_%j.err

# Q4-Pipeline fuer den finalen Ministral-3B-Studenten:
#   1. LoRA-Adapter in bf16-Base mergen (scripts/32_merge_adapter.py)
#   2. GGUF-Konvertierung (llama.cpp convert_hf_to_gguf.py, f16)
#   3. Quantisierung Q4_K_M (llama-quantize)
#   4. EVAL-100-Generierung gegen lokalen llama-server (scripts/33_quant_generate.py)
# Jeder Schritt ist idempotent (skip, wenn Artefakt existiert).

set -euo pipefail

echo "=================================================================="
echo "the app Q4-Quantisierung + Generierung at $(date)"
echo "Job ID: ${SLURM_JOB_ID:-unknown}, Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo 'no gpu detected')"
echo "=================================================================="

module purge 2>/dev/null || true
module load cuda/cuda-12.6 2>/dev/null || true

SUBMIT_DIR="/scratch/user/simplify_es"
SCRATCH_ROOT="${SCRATCH_ROOT:-/nfs/scratch/staff/user}"
CACHE_DIR="${CACHE_DIR:-$SCRATCH_ROOT/.cache}"
CONDA_ENV_DIR="${CONDA_ENV_DIR:-$SCRATCH_ROOT/.conda_envs/llm_ft_comparison}"
LLAMA_DIR="${LLAMA_DIR:-$SCRATCH_ROOT/llama.cpp}"

export HF_HOME="${HF_HOME:-$CACHE_DIR/hf}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$CACHE_DIR/datasets}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE_DIR/triton}"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled

cd "$SUBMIT_DIR"
export CONDA_PREFIX="$CONDA_ENV_DIR"
export PATH="$CONDA_ENV_DIR/bin:$PATH"
hash -r

MODEL="${MODEL:-mistralai/Ministral-3-3B-Instruct-2512-BF16}"
ADAPTER="${ADAPTER:-outputs/training/ministral3-3b-es-dpo-medium}"
MERGED="${MERGED:-outputs/models/ministral3-3b-es-dpo-medium-merged}"
F16_GGUF="${F16_GGUF:-outputs/models/ministral3-3b-es-dpo-medium-f16.gguf}"
Q4_GGUF="${Q4_GGUF:-outputs/models/ministral3-3b-es-dpo-medium-Q4_K_M.gguf}"
TEXTS="${TEXTS:-outputs/eval_texts.jsonl}"
OUTPUT_PATH="${OUTPUT_PATH:-outputs/refine/loop_eval_student-dpo-medium-q4_ministral3-3b.json}"
PORT="${PORT:-8090}"
GEN_LIMIT="${GEN_LIMIT:-}"

# --- 1. Merge -------------------------------------------------------------
if [ -f "$MERGED/model.safetensors.index.json" ] || ls "$MERGED"/*.safetensors >/dev/null 2>&1; then
    echo "[SKIP] Merge — $MERGED existiert"
else
    python -B scripts/32_merge_adapter.py \
        --model "$MODEL" --adapter "$ADAPTER" --output "$MERGED"
fi
touch "$MERGED/.merge_done"

# --- 1b. Tensor-Namen normalisieren (transformers-5.5-Resave vs. Original) --
python -B scripts/35_fix_tensor_names.py --dir "$MERGED"

# --- Warten auf llama.cpp-Build (laeuft ggf. noch auf dem Login-Knoten) -----
for i in $(seq 1 90); do
    if [ -x "$LLAMA_DIR/build/bin/llama-quantize" ] && [ -x "$LLAMA_DIR/build/bin/llama-server" ]; then
        break
    fi
    [ "$i" = "1" ] && echo "[INFO] warte auf llama.cpp-Build ($LLAMA_DIR/build/bin)…"
    sleep 60
done
if [ ! -x "$LLAMA_DIR/build/bin/llama-quantize" ]; then
    echo "[ERROR] llama.cpp-Build nicht gefunden nach 90 min: $LLAMA_DIR/build/bin"
    exit 1
fi

# --- 2. GGUF f16 ------------------------------------------------------------
if [ -f "$F16_GGUF" ]; then
    echo "[SKIP] Konvertierung — $F16_GGUF existiert"
else
    python -B "$LLAMA_DIR/convert_hf_to_gguf.py" "$MERGED" \
        --outfile "$F16_GGUF" --outtype f16
fi

# --- 3. Q4_K_M --------------------------------------------------------------
if [ -f "$Q4_GGUF" ]; then
    echo "[SKIP] Quantisierung — $Q4_GGUF existiert"
else
    "$LLAMA_DIR/build/bin/llama-quantize" "$F16_GGUF" "$Q4_GGUF" Q4_K_M
fi
ls -lh "$Q4_GGUF"

# --- 4. Generierung ----------------------------------------------------------
"$LLAMA_DIR/build/bin/llama-server" -m "$Q4_GGUF" \
    --jinja -c 12288 -ngl 99 --threads "${SLURM_CPUS_PER_TASK:-16}" \
    --host 127.0.0.1 --port "$PORT" > "logs/llama_server_${SLURM_JOB_ID:-manual}.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

for i in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        echo "[INFO] llama-server bereit (nach ${i}s)"
        break
    fi
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        echo "[ERROR] llama-server gestorben — siehe logs/llama_server_*.log"
        exit 1
    fi
    sleep 1
done

LIMIT_ARGS=()
if [ -n "$GEN_LIMIT" ]; then LIMIT_ARGS=(--limit "$GEN_LIMIT"); fi

python -B scripts/33_quant_generate.py \
    --server "http://127.0.0.1:$PORT" \
    --texts "$TEXTS" \
    --output "$OUTPUT_PATH" \
    "${LIMIT_ARGS[@]}"

echo ""
echo "Done at $(date). Output: $OUTPUT_PATH"
