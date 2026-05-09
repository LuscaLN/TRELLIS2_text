#!/usr/bin/env bash
# Stage 22 -- Re-caption dataset via REMOTE VLM API (OpenAI-compatible)
#
# Runs on the local RTX 4090; sends images BASE64-encoded to the remote B200.
#
# Prerequisites:
#   - pip install openai pillow pandas tqdm
#   - metadata.csv with 'captions' column
#   - renders_cond/<sha256>/*.png exist
#   - Environment variables (or edit below):
#       VLM_BASE_URL  (default: http://200.137.197.131:60002/v1)
#       VLM_API_KEY   (default: NINGUEM-TA-PURO-2K26)
#       VLM_MODEL     (default: kimi-k26)
#
# Usage:
#   bash scripts/22_recaption_api.sh
#
# Environment overrides:
#   ROOT          -- dataset root (default: datasets/ObjaverseXL_sketchfab)
#   NUM_WORKERS   -- parallel Python processes (default: 4)
#   IMAGES_PER_ASSET -- 1 or 2 renders sent per call (default: 1)

set -euo pipefail

ROOT="${DATA_ROOT:-datasets/ObjaverseXL_sketchfab}"
NUM_WORKERS="${NUM_WORKERS:-4}"
IMAGES_PER_ASSET="${IMAGES_PER_ASSET:-1}"

echo "================================================"
echo " TRELLIS 2 -- Re-captioning via REMOTE VLM API"
echo " Root:                $ROOT"
echo " API endpoint:        ${VLM_BASE_URL:-http://200.137.197.131:60002/v1}"
echo " Model:               ${VLM_MODEL:-kimi-k26}"
echo " Workers (local):     $NUM_WORKERS"
echo " Images per asset:    $IMAGES_PER_ASSET"
echo "================================================"

# Check dependencies
python -c "import openai, PIL, pandas" 2>/dev/null || {
    echo "[ERROR] Missing dependencies. Install with:"
    echo "  pip install openai pillow pandas tqdm"
    exit 1
}

for rank in $(seq 0 $((NUM_WORKERS - 1))); do
  python data_toolkit/recaption_api.py \
      --root "$ROOT" \
      --rank $rank \
      --world_size $NUM_WORKERS \
      --images_per_asset "$IMAGES_PER_ASSET" &
done
wait

echo ""
echo "================================================"
echo " Re-captioning COMPLETE"
echo " Merging into metadata.csv..."
python data_toolkit/build_metadata.py ObjaverseXL_sketchfab --root "$ROOT"
echo " Done."
echo "================================================"
