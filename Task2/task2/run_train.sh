#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

ROOT="$(cd ../.. && pwd)"
TRAIN_ROOT="${GAVE2_TRAIN_ROOT:-$ROOT/../../GAVE2_preliminary/training}"
OUTPUT_DIR="${GAVE2_TASK2_OUTPUT:-$ROOT/Task2/task2/out}"
FR_WEIGHTS="${GAVE2_FR_WEIGHTS:-$ROOT/Task2/FR-UNet-master/pretrained_weights/DRIVE/checkpoint-epoch40.pth}"

python train.py \
  --train-root "$TRAIN_ROOT" \
  --output-dir "$OUTPUT_DIR" \
  --fr-pretrained-weights "$FR_WEIGHTS" \
  --image-size 1024 1536 \
  --base-channels 16 \
  --batch-size 1 \
  --epochs 200 \
  --learning-rate 1e-4 \
  --fr-learning-rate 1e-5 \
  --num-workers 4 \
  --val-ratio 0.2 \
  --early-stopping-patience 10 \
  --amp
