#!/usr/bin/env bash
# Sequential SLat-flow ablation training (A0–A6), unified 14-block configs.
#
# Prerequisite: ObjaverseXL_sketchfab with shape latents + cond renders
#   (e.g. after scripts/10_build_dataset_10k.sh stages 1–7).
#
# Env:
#   DATASET_ROOT  — default: datasets/ObjaverseXL_sketchfab
#   MAX_STEPS     — if set and not 50000, patches trainer max_steps into a temp JSON
#   NUM_GPUS      — default: 1
#   SKIP_DONE     — if 1, skip runs whose output dir already has ckpts/
#
# Run from repo root:  bash scripts/16_ablations_slat.sh
set -e

CONDA_ENV="trellis2"
ROOT="${DATASET_ROOT:-datasets/ObjaverseXL_sketchfab}"
SHAPE_LATENT_DIR="$ROOT/shape_latents/shape_enc_next_dc_f16c32_fp16_512"
RENDER_COND_DIR="$ROOT/renders_cond"
OUT_BASE="${OUT_BASE:-results/ablations/slat}"
MAX_STEPS="${MAX_STEPS:-50000}"
NUM_GPUS="${NUM_GPUS:-1}"
SKIP_DONE="${SKIP_DONE:-0}"

ABLATIONS=(
  # "configs/gen/ablations/slat/A0_baseline.json:${OUT_BASE}/A0_baseline"
  # "configs/gen/ablations/slat/A1_naive_mask75.json:${OUT_BASE}/A1_naive_mask75"
  # "configs/gen/ablations/slat/A2_mixer_no_mask.json:${OUT_BASE}/A2_mixer_no_mask"
  # "configs/gen/ablations/slat/A3_mixer_mask75.json:${OUT_BASE}/A3_mixer_mask75"
  # "configs/gen/ablations/slat/A4_reuse_2x.json:${OUT_BASE}/A4_reuse_2x"
  "configs/gen/ablations/slat/A5_reuse_3x.json:${OUT_BASE}/A5_reuse_3x"
  # "configs/gen/ablations/slat/A6_combined.json:${OUT_BASE}/A6_combined"
)

echo "========================================"
echo " TRELLIS2 — SLat ablations (A0–A6)"
echo " Dataset root:  $ROOT"
echo " Shape latents: $SHAPE_LATENT_DIR"
echo " Output base:   $OUT_BASE"
echo " MAX_STEPS:     $MAX_STEPS"
echo " NUM_GPUS:      $NUM_GPUS"
echo "========================================"

echo "Checking dataset readiness..."
python -c "
import pandas as pd, os, glob, sys
root = '$ROOT'
sl_csvs = glob.glob(os.path.join(root, 'shape_latents', '*', 'metadata.csv'))
enc = 0
if sl_csvs:
    sl_df = pd.concat([pd.read_csv(f) for f in sl_csvs]).drop_duplicates('sha256')
    enc = int((sl_df.get('shape_latent_encoded', pd.Series(dtype=bool)) == True).sum())
rc_path = os.path.join(root, 'renders_cond', 'metadata.csv')
rnd = 0
if os.path.exists(rc_path):
    rc_df = pd.read_csv(rc_path)
    rnd = int((rc_df.get('cond_rendered', pd.Series(dtype=bool)) == True).sum())
ready = min(enc, rnd)
print(f'  Shape latents : {enc}')
print(f'  Cond renders  : {rnd}')
print(f'  Ready         : {ready}')
if ready < 100:
    print('  ERROR: need at least 100 ready samples (run 10_build_dataset_10k.sh or 12_build_dataset_1k.sh).')
    sys.exit(1)
"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

patch_config() {
  local cfg="$1"
  if [ "$MAX_STEPS" = "50000" ]; then
    echo "$cfg"
    return
  fi
  local tmp
  tmp=$(mktemp /tmp/slat_ablation_XXXXXX.json)
  python -c "
import json
cfg = json.load(open(r'''$cfg'''))
cfg['trainer']['args']['max_steps'] = int(r'''$MAX_STEPS''')
json.dump(cfg, open(r'''$tmp''', 'w'), indent=2)
print(r'''$tmp''', end='')
"
}

for entry in "${ABLATIONS[@]}"; do
  CONFIG="${entry%%:*}"
  OUTDIR="${entry##*:}"
  NAME="$(basename "$OUTDIR")"
  echo ""
  echo "----------------------------------------"
  echo " Run: $NAME"
  echo "----------------------------------------"

  if [ "$SKIP_DONE" = "1" ] && compgen -G "$OUTDIR/ckpts/*.pt" > /dev/null 2>&1; then
    echo "  SKIP (ckpts exist in $OUTDIR)"
    continue
  fi

  T0=$(date +%s)
  CONFIG_USED=$(patch_config "$CONFIG")
  python train.py \
    --config "$CONFIG_USED" \
    --output_dir "$OUTDIR" \
    --num_gpus "$NUM_GPUS" \
    --data_dir "{\"ObjaverseXL_sketchfab\": {\"base\": \"$ROOT\", \"shape_latent\": \"$SHAPE_LATENT_DIR\", \"render_cond\": \"$RENDER_COND_DIR\"}}"
  T1=$(date +%s)
  echo "  Wall time (s): $((T1 - T0))"
done

echo ""
echo "========================================"
echo " All SLat ablation runs finished."
echo " TensorBoard: tensorboard --logdir $OUT_BASE"
echo " Evaluate:    python evaluate_ablations.py --results_dir $OUT_BASE --model_type slat"
echo "========================================"
