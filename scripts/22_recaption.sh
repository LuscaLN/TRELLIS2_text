#!/usr/bin/env bash
# Stage 22 -- Re-caption dataset with Kimi-VL 2.6 (or compatible VLM)
# Prerequisites:
#   - metadata.csv with 'captions' column
#   - renders_cond/[sha256]/*.png exist
# Usage:
#   bash scripts/22_recaption.sh
# Environment:
#   ROOT        -- dataset root (default: datasets/ObjaverseXL_sketchfab)
#   VLM_MODEL   -- HuggingFace model name (default: moonshotai/Kimi-VL-A3B-Instruct-2.6)
#   NUM_WORKERS -- number of parallel workers (default: 1)
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-trellis2}"
ROOT="${DATA_ROOT:-datasets/ObjaverseXL_sketchfab}"
VLM_MODEL="${VLM_MODEL:-moonshotai/Kimi-VL-A3B-Instruct-2.6}"
NUM_WORKERS="${NUM_WORKERS:-1}"
FILTER="${FILTER_KEYWORDS:-number,logo,letter,symbol,writing,text}"

echo "==============================================="
echo " TRELLIS 2 -- Re-captioning with VLM"
echo " Root:       $ROOT"
echo " VLM:        $VLM_MODEL"
echo " Workers:    $NUM_WORKERS"
echo "==============================================="

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

for rank in $(seq 0 $((NUM_WORKERS - 1))); do
  python data_toolkit/recaption.py \
      --root "$ROOT" \
      --rank $rank \
      --world_size $NUM_WORKERS \
      --vlm_model "$VLM_MODEL" \
      --filter_keywords "$FILTER" &
done
wait

echo ""
echo "==============================================="
echo " Re-captioning COMPLETE"
echo " Now run: python data_toolkit/build_metadata.py DATASET_NAME --root $ROOT"
echo "   to merge the new caption_finetuned/ column into metadata.csv"
echo "==============================================="
