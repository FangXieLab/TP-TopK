#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-./data}"
DATASET="${DATASET:-cifar10}"
OUTDIR="${OUTDIR:-results/smoke}"
SEED="${SEED:-0}"
EPOCHS="${EPOCHS:-4}"
PHASE1_EPOCHS="${PHASE1_EPOCHS:-2}"
ACTIVE_RATE="${ACTIVE_RATE:-0.4}"
INITIAL_ACTIVE_RATE="${INITIAL_ACTIVE_RATE:-1.0}"
BATCHSIZE="${BATCHSIZE:-1000}"
MAX_MICROBATCH_SIZE="${MAX_MICROBATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SAMPLING_SCHEME="${SAMPLING_SCHEME:-poisson}"
CLIP="${CLIP:-2.0}"
LR="${LR:-0.05}"
MOMENTUM="${MOMENTUM:-0.0}"
MODEL="${MODEL:-dpcnn}"
GN_GROUPS="${GN_GROUPS:-4}"
EPS="${EPS:-8.0}"
DELTA="${DELTA:-1e-5}"
DOWNLOAD_FLAG=()
if [[ "${DOWNLOAD_DATA:-0}" == "1" ]]; then
  DOWNLOAD_FLAG=(--download-data)
fi

mkdir -p "${OUTDIR}"

COMMON=(
  --python-bin "${PYTHON_BIN}"
  --path-to-data "${DATA_DIR}"
  --dataset "${DATASET}"
  --outdir "${OUTDIR}"
  --seed "${SEED}"
  --epochs "${EPOCHS}"
  --phase1-epochs "${PHASE1_EPOCHS}"
  --active-rate "${ACTIVE_RATE}"
  --initial-active-rate "${INITIAL_ACTIVE_RATE}"
  --batchsize "${BATCHSIZE}"
  --max-microbatch-size "${MAX_MICROBATCH_SIZE}"
  --num-workers "${NUM_WORKERS}"
  --sampling-scheme "${SAMPLING_SCHEME}"
  --clip "${CLIP}"
  --lr "${LR}"
  --momentum "${MOMENTUM}"
  --model "${MODEL}"
  --gn-groups "${GN_GROUPS}"
  --eps "${EPS}"
  --delta "${DELTA}"
  --no-diagnostics
  "${DOWNLOAD_FLAG[@]}"
)

for method in \
  "DP-SGD" \
  "TP-Rand" \
  "TP-TopK" \
  "ON-Rand" \
  "ON-TopK"
do
  "${PYTHON_BIN}" scripts/run_method.py --method "${method}" "${COMMON[@]}"
done

"${PYTHON_BIN}" scripts/summarize_results.py \
  --input-dir "${OUTDIR}" \
  --output "${OUTDIR}/summary.csv"

echo "Smoke results: ${OUTDIR}"
