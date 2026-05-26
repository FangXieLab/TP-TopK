#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-./data}"
DATASET="${DATASET:-cifar10}"
OUTDIR="${OUTDIR:-results/core5}"
SEEDS="${SEEDS:-0 1 2}"
EPOCHS="${EPOCHS:-90}"
PHASE1_EPOCHS="${PHASE1_EPOCHS:-27}"
ACTIVE_RATE="${ACTIVE_RATE:-0.4}"
INITIAL_ACTIVE_RATE="${INITIAL_ACTIVE_RATE:-1.0}"
BATCHSIZE="${BATCHSIZE:-1000}"
MAX_MICROBATCH_SIZE="${MAX_MICROBATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SAMPLING_SCHEME="${SAMPLING_SCHEME:-poisson}"
CLIP="${CLIP:-2.0}"
LR="${LR:-0.05}"
MOMENTUM="${MOMENTUM:-0.9}"
MODEL="${MODEL:-dpcnn}"
GN_GROUPS="${GN_GROUPS:-4}"
EPS="${EPS:-8.0}"
DELTA="${DELTA:-1e-5}"
REFRESH="${REFRESH:-1}"
SCORE_BETA="${SCORE_BETA:-0.9}"
ONLINE_SCORE_MODE="${ONLINE_SCORE_MODE:-clamped_ema}"
EXPLORE_FRAC="${EXPLORE_FRAC:-0.1}"
DOWNLOAD_FLAG=()
if [[ "${DOWNLOAD_DATA:-0}" == "1" ]]; then
  DOWNLOAD_FLAG=(--download-data)
fi

mkdir -p "${OUTDIR}"

for seed in ${SEEDS}; do
  for method in \
    "DP-SGD" \
    "TP-Rand" \
    "TP-TopK" \
    "ON-Rand" \
    "ON-TopK"
  do
    "${PYTHON_BIN}" scripts/run_method.py \
      --method "${method}" \
      --python-bin "${PYTHON_BIN}" \
      --path-to-data "${DATA_DIR}" \
      --dataset "${DATASET}" \
      --outdir "${OUTDIR}" \
      --seed "${seed}" \
      --epochs "${EPOCHS}" \
      --phase1-epochs "${PHASE1_EPOCHS}" \
      --active-rate "${ACTIVE_RATE}" \
      --initial-active-rate "${INITIAL_ACTIVE_RATE}" \
      --batchsize "${BATCHSIZE}" \
      --max-microbatch-size "${MAX_MICROBATCH_SIZE}" \
      --num-workers "${NUM_WORKERS}" \
      --sampling-scheme "${SAMPLING_SCHEME}" \
      --clip "${CLIP}" \
      --lr "${LR}" \
      --momentum "${MOMENTUM}" \
      --model "${MODEL}" \
      --gn-groups "${GN_GROUPS}" \
      --eps "${EPS}" \
      --delta "${DELTA}" \
      --refresh "${REFRESH}" \
      --score-beta "${SCORE_BETA}" \
      --online-score-mode "${ONLINE_SCORE_MODE}" \
      --explore-frac "${EXPLORE_FRAC}" \
      "${DOWNLOAD_FLAG[@]}"
  done
done

"${PYTHON_BIN}" scripts/summarize_results.py \
  --input-dir "${OUTDIR}" \
  --output "${OUTDIR}/summary.csv"

echo "Core5 results: ${OUTDIR}"
