#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

ROOT="$(cd ../.. && pwd)"
WORKSPACE="$(cd ../.. && cd .. && pwd)"
IMAGE_DIR="${GAVE2_VALIDATION_IMAGES:-$WORKSPACE/GAVE2_preliminary/validation/images}"
TEAM_DIR="${GAVE2_TASK3_OUTPUT:-$ROOT/Task3/task3/submission}"

python task3_pipeline.py \
  --image-dir "$IMAGE_DIR" \
  --task2-dir "${GAVE2_TASK2_OUTPUT:-$ROOT/Task2/task2/Task2}" \
  --team-dir "$TEAM_DIR" \
  --disc-model "$ROOT/Task3/MNet_DeepCDR-master/mnet_deep_cdr/deep_model/Model_DiscSeg_ORIGA.h5" \
  --mnet-model "$ROOT/Task3/MNet_DeepCDR-master/mnet_deep_cdr/deep_model/Model_MNet_REFUGE.h5" \
  --od-mask-dir "$TEAM_DIR/_od_masks" \
  --threshold 0.5 \
  --gpu-id 0 \
  --reuse-od
