# TP-TopK DP-SGD

Code for **When Do Fewer Coordinates Suffice in DP-SGD?**

This repository keeps the main execution path needed to run the paper's five controlled DP variants. It excludes plotting-only scripts, generated results, local caches, checkpoints, and development notes.

## Included methods

| Method | Runner | Role |
|---|---|---|
| `DP-SGD` | `runners/train_two_phase_topk.py` | dense DP-SGD baseline |
| `TP-Rand` | `runners/train_two_phase_topk.py` | two-phase random-support baseline |
| `TP-TopK` | `runners/train_two_phase_topk.py` | two-phase learned-support method |
| `ON-Rand` | `runners/train_online.py` | online random-support ablation |
| `ON-TopK` | `runners/train_online.py` | online learned-support ablation |

Use the method names shown above with `scripts/run_method.py`.

## Layout

```text
tp-topk-dpsgd/
├── configs/main/              # main-table dataset settings for reference
├── rs_core5/                  # shared privacy, masking, result, model, and IO utilities
├── runners/                   # preserved training runners
├── scripts/                   # experiment entry points
├── README.md
├── requirements.txt
└── pyproject.toml
```

## Data and output flow

```text
Paper method name
  → scripts/run_method.py
    ✅ maps paper names to internal runner methods

scripts/run_method.py
  → runners/train_two_phase_topk.py / runners/train_online.py
    ✅ executes DP-SGD, TP-Rand, TP-TopK, ON-Rand, ON-TopK

runner output
  → raw CSV
    ✅ stores per-run epsilon, delta, sigma, seed, active rate, and accuracy

raw CSV
  → unified_results.csv
    ✅ normalizes all methods into one schema

unified_results.csv
  → summary.csv
    ✅ aggregates mean/std over seeds
```

```text
local dataset
  → data/
    ❌ not committed

training outputs
  → results/
    ❌ not committed by default

phase-1 cache
  → phase1_cache/
    ❌ not committed

model checkpoints
  → checkpoints/
    ❌ not committed
```

## Installation

Python 3.10+ is recommended.

```bash
conda create -n tp-topk python=3.10 -y
conda activate tp-topk
pip install -r requirements.txt
pip install -e .
```

## Quick static check

```bash
python -m compileall .
python scripts/run_method.py --method TP-TopK --outdir /tmp/tp_topk_dry --dry-run
```

## Smoke run

Set `DOWNLOAD_DATA=1` to let torchvision download supported datasets.

```bash
DOWNLOAD_DATA=1 DATA_DIR=./data OUTDIR=results/smoke bash scripts/run_smoke.sh
```

## Main controlled comparison

Example CIFAR-10 run for the five methods with matched settings:

```bash
DATASET=cifar10 \
DATA_DIR=/path/to/cifar10 \
OUTDIR=results/core5 \
SEEDS="0 1 2" \
EPS=8 \
EPOCHS=90 \
PHASE1_EPOCHS=27 \
ACTIVE_RATE=0.4 \
bash scripts/run_core5_sweep.sh
```

Outputs:

```text
results/core5/raw/*.csv
results/core5/unified_results.csv
results/core5/summary.csv
```

## Single-method interface

```bash
python scripts/run_method.py \
  --method TP-TopK \
  --dataset cifar10 \
  --path-to-data /path/to/cifar10 \
  --outdir results/tp_topk \
  --seed 0 \
  --epochs 90 \
  --phase1-epochs 27 \
  --active-rate 0.4 \
  --eps 8 \
  --delta 1e-5
```

Supported method names:

```text
DP-SGD, TP-Rand, TP-TopK, ON-Rand, ON-TopK
```

## Privacy accounting notes

All DP methods are run under the requested target `(epsilon, delta)` setting. For two-phase methods, Phase 1 and Phase 2 RDP histories are composed. The warm-up checkpoint, coordinate scores, selected support, and mask are post-processing of DP warm-up outputs and are not charged as separate privacy mechanisms.

## Excluded from this repository

- Tests and developer-only validation files
- Plotting scripts and post-hoc figure-generation scripts
- Hyperparameter search inventories
- Local datasets
- Generated results
- Phase-1 caches
- Model checkpoints
