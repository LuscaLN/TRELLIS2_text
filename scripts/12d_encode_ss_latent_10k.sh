#!/usr/bin/env bash
# Encode Sparse Structure (SS) latents after building the ~10k ObjaverseXL dataset.
#
# Prerequisite: run scripts/10_build_dataset_10k.sh first (shape latents + cond renders).
# Same logic as 12d_encode_ss_latent_1k.sh; only paths and readiness thresholds differ.
#
# Run from repo root:  bash scripts/12d_encode_ss_latent_10k.sh
set -e

CONDA_ENV="trellis2"
ROOT="datasets/ObjaverseXL_sketchfab"
SOURCE="sketchfab"
SHAPE_LATENT_NAME="shape_enc_next_dc_f16c32_fp16_512"
SS_ENC_PRETRAINED="microsoft/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16"
SS_RESOLUTION=64

echo "========================================"
echo " TRELLIS2 — SS Latent Encoding (10k)"
echo " Root:          $ROOT"
echo " Shape latents: $SHAPE_LATENT_NAME"
echo " SS encoder:    $SS_ENC_PRETRAINED"
echo " SS resolution: $SS_RESOLUTION"
echo " Estimated time: ~20-40 min on RTX 3090 for ~10k objects"
echo "========================================"
echo ""

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

echo "[1/3] Checking prerequisites..."
python -c "
import pandas as pd, os, glob, sys

root = '$ROOT'
sl_csvs = glob.glob(os.path.join(root, 'shape_latents', '*', 'metadata.csv'))
enc = 0
if sl_csvs:
    sl_df = pd.concat([pd.read_csv(f) for f in sl_csvs]).drop_duplicates('sha256')
    enc = int((sl_df.get('shape_latent_encoded', pd.Series(dtype=bool)) == True).sum())

print(f'  Shape latents encoded : {enc}')
if enc < 100:
    print('  ERROR: fewer than 100 shape latents found.')
    print('  Run scripts/10_build_dataset_10k.sh first (through stage 6).')
    sys.exit(1)
print('  OK — shape latents found, proceeding.')
"

echo ""
echo "[2/3] Encoding SS latents (GPU)..."
python data_toolkit/encode_ss_latent.py \
    --root "$ROOT" \
    --shape_latent_root "$ROOT" \
    --shape_latent_name "$SHAPE_LATENT_NAME" \
    --resolution "$SS_RESOLUTION" \
    --enc_pretrained "$SS_ENC_PRETRAINED"

echo ""
echo "[3/3] Updating metadata..."
python data_toolkit/build_metadata.py ObjaverseXL \
    --source "$SOURCE" \
    --root "$ROOT"

echo ""
echo "========================================"
echo " SS Latent Encoding (10k) COMPLETE"
python -c "
import pandas as pd, os, glob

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
print(f'  SS latents encoded : {ss_enc}')
print(f'  Cond renders done  : {rnd}')
print(f'  Ready for SS flow  : {ready}')
print('')
print('  Next: bash scripts/17_ablations_ss.sh')
"
echo "========================================"
