#!/usr/bin/env bash
# Stage 20 — Texturing model with image+text conditioning (Strategy A, RTX 4090)
#
# Prerequisites:
#   - Texturing latents encoded (tex_latents/ exists)
#   - Conditioning renders built (renders_cond/ exists)
#   - metadata.csv with 'captions' column present (run 22_recaption.sh first)
#
# Hardware: 1x RTX 4090 (24 GB)
# Resolution: 512px, batch_size=1
# Text encoder: FLAN-T5-Base (768-dim) + LoRA r=8
# Strategy A: concatenation + gated projector — flow LoRA disabled
# Steps: 30 000 (~24 h on a single 4090)
#
# Run from repo root:
#   bash scripts/20_train_texturing_text_short.sh
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-trellis2}"
ROOT="${DATA_ROOT:-datasets/ObjaverseXL_sketchfab}"
TEX_LATENT_DIR="$ROOT/tex_latents/tex_slat_enc_next_dc_f16c32_fp16"
RENDER_COND_DIR="$ROOT/renders_cond"
CONFIG="configs/gen/slat_flow_imgshape2tex_text_short_512_4090.json"
OUTPUT_DIR="${OUTPUT_DIR:-results/slat_flow_texturing_text_short_512}"
NUM_GPUS="${NUM_GPUS:-1}"

echo "================================================================"
echo " TRELLIS 2 — Texturing Text+Image Conditioning (Short / 4090)"
echo " Config:      $CONFIG"
echo " Output:      $OUTPUT_DIR"
echo " Data root:   $ROOT"
echo " GPUs:        $NUM_GPUS"
echo " Steps:       30 000"
echo " Strategy:    A  (concat + gated projector, no flow LoRA)"
echo "================================================================"
echo ""
echo "NOTE: On first run, FLAN-T5-Base (~250 MB) and DINOv3 ViT-L/16 (~1.2 GB)"
echo "      will be downloaded from HuggingFace."
echo "      The frozen texturing denoiser (~2.7 GB) will be loaded from:"
echo "      microsoft/TRELLIS.2-4B/ckpts/tex_slat_flow_dit_1_3B_512_bf16"
echo ""

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

# Reduce VRAM fragmentation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Tokeniser parallelism warning suppression
export TOKENIZERS_PARALLELISM=false

DATA_ARG="{\"ObjaverseXL_sketchfab\": {\"base\": \"$ROOT\", \"tex_latent\": \"$TEX_LATENT_DIR\", \"render_cond\": \"$RENDER_COND_DIR\"}}"

python train.py \
    --config "$CONFIG" \
    --output_dir "$OUTPUT_DIR" \
    --num_gpus "$NUM_GPUS" \
    --data_dir "$DATA_ARG" \
    "$@"

echo ""
echo "================================================================"
echo " Training COMPLETE"
echo " Checkpoints: $OUTPUT_DIR/ckpts/"
echo "================================================================"
