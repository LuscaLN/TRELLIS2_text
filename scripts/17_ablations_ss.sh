#!/usr/bin/env bash
# Sequential sparse-structure flow ablation training (B0–B6), unified 14-block configs.
#
# Prerequisite: shape latents + cond renders + SS latents encoded
#   (scripts/10_build_dataset_10k.sh + scripts/12d_encode_ss_latent_10k.sh).
#
# Env:
#   DATASET_ROOT  — default: datasets/ObjaverseXL_sketchfab
#   MAX_STEPS     — if set and not 50000, patches trainer max_steps
#   NUM_GPUS      — default: 1
#   SKIP_DONE     — if 1, skip runs whose output dir already has ckpts/
#
# Run from repo root:  bash scripts/17_ablations_ss.sh
set -e

CONDA_ENV="trellis2"
ROOT="${DATASET_ROOT:-datasets/ObjaverseXL_sketchfab}"
SS_LATENT_DIR="$ROOT/ss_latents/ss_enc_conv3d_16l8_fp16_64"
RENDER_COND_DIR="$ROOT/renders_cond"
OUT_BASE="${OUT_BASE:-results/ablations/ss}"
MAX_STEPS="${MAX_STEPS:-50000}"
NUM_GPUS="${NUM_GPUS:-1}"
SKIP_DONE="${SKIP_DONE:-0}"

ABLATIONS=(
  "configs/gen/ablations/ss/B0_baseline.json:${OUT_BASE}/B0_baseline"
  "configs/gen/ablations/ss/B1_naive_mask75.json:${OUT_BASE}/B1_naive_mask75"
  "configs/gen/ablations/ss/B2_mixer_no_mask.json:${OUT_BASE}/B2_mixer_no_mask"
  "configs/gen/ablations/ss/B3_mixer_mask75.json:${OUT_BASE}/B3_mixer_mask75"
  "configs/gen/ablations/ss/B4_reuse_2x.json:${OUT_BASE}/B4_reuse_2x"
  "configs/gen/ablations/ss/B5_reuse_3x.json:${OUT_BASE}/B5_reuse_3x"
  "configs/gen/ablations/ss/B6_combined.json:${OUT_BASE}/B6_combined"
)

echo "========================================"
echo " TRELLIS2 — SS-flow ablations (B0–B6)"
echo " Dataset root:  $ROOT"
echo " SS latents:    $SS_LATENT_DIR"
echo " Output base:   $OUT_BASE"
echo " MAX_STEPS:     $MAX_STEPS"
echo " NUM_GPUS:      $NUM_GPUS"
echo "========================================"

echo "Checking dataset readiness..."
python -c "
import pandas as pd, os, glob, sys
root = '$ROOT'
ss_csvs = glob.glob(os.path.join(root, 'ss_latents', '*', 'metadata.csv'))
ss_enc = 0
if ss_csvs:
    ss_df = pd.concat([pd.read_csv(f) for f in ss_csvs]).drop_duplicates('sha256')
    ss_enc = int((ss_df.get('ss_latent_encoded', pd.Series(dtype=bool)) == True).sum())
rc_path = os.path.join(root, 'renders_cond', 'metadata.csv')
rnd = 0
if os.path.exists(rc_path):
    rc_df = pd.read_csv(rc_path)
    rnd = int((rc_df.get('cond_rendered', pd.Series(dtype=bool)) == True).sum())
ready = min(ss_enc, rnd)
print(f'  SS latents   : {ss_enc}')
print(f'  Cond renders : {rnd}')
print(f'  Ready        : {ready}')
if ready < 100:
    print('  ERROR: need SS latents + cond renders (run 12d_encode_ss_latent_10k.sh after data build).')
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
  tmp=$(mktemp /tmp/ss_ablation_XXXXXX.json)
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
    --data_dir "{\"ObjaverseXL_sketchfab\": {\"base\": \"$ROOT\", \"ss_latent\": \"$SS_LATENT_DIR\", \"render_cond\": \"$RENDER_COND_DIR\"}}"
  T1=$(date +%s)
  echo "  Wall time (s): $((T1 - T0))"
done

echo ""
echo "========================================"
echo " All SS ablation runs finished."
echo " TensorBoard: tensorboard --logdir $OUT_BASE"
echo " Evaluate:    python evaluate_ablations.py --results_dir $OUT_BASE --model_type ss"
echo "========================================"
