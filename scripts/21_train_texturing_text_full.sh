#!/usr/bin/env bash
# Stage 21 — Texturing model with image+text conditioning (Strategy C, B200)
#
# Prerequisites:
#   - Texturing latents encoded at 1024px (tex_latents/ exists)
#   - Conditioning renders built at 1024px (renders_cond/ exists)
#   - metadata.csv with 'captions' column (run 22_recaption.sh first)
#   - (Recommended) A checkpoint from stage 20 as warm-start; set WARM_CKPT below
#
# Hardware: 1–8x NVIDIA B200 (192 GB each)
# Resolution: 1024px, batch_size=4 per GPU
# Text encoder: FLAN-T5-XL (2048-dim) + LoRA r=16
# Strategy C: concat + gated projector + GatedLoRA injected into flow cross-attn (r=8)
# Steps: 150 000
#
# Environment variables (override at call site):
#   NUM_GPUS   — number of GPUs (default 8)
#   DATA_ROOT  — dataset base directory (default datasets/ObjaverseXL_sketchfab)
#   OUTPUT_DIR — where to write checkpoints (default results/slat_flow_texturing_text_full_1024)
#   WARM_CKPT  — path to a short-run checkpoint to warm-start (optional)
#
# Run from repo root:
#   NUM_GPUS=8 bash scripts/21_train_texturing_text_full.sh
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-trellis2}"
ROOT="${DATA_ROOT:-datasets/ObjaverseXL_sketchfab}"
TEX_LATENT_DIR="$ROOT/tex_latents/tex_slat_enc_next_dc_f16c32_fp16"
RENDER_COND_DIR="$ROOT/renders_cond"
CONFIG="configs/gen/slat_flow_imgshape2tex_text_full_1024_b200.json"
OUTPUT_DIR="${OUTPUT_DIR:-results/slat_flow_texturing_text_full_1024}"
NUM_GPUS="${NUM_GPUS:-8}"
WARM_CKPT="${WARM_CKPT:-}"

echo "================================================================"
echo " TRELLIS 2 — Texturing Text+Image Conditioning (Full / B200)"
echo " Config:      $CONFIG"
echo " Output:      $OUTPUT_DIR"
echo " Data root:   $ROOT"
echo " GPUs:        $NUM_GPUS"
echo " Steps:       150 000"
echo " Strategy:    C  (concat + gated projector + GatedLoRA on flow)"
if [[ -n "$WARM_CKPT" ]]; then
    echo " Warm-start:  $WARM_CKPT"
fi
echo "================================================================"
echo ""
echo "NOTE: On first run, FLAN-T5-XL (~5 GB) and DINOv3 ViT-L/16 (~1.2 GB)"
echo "      will be downloaded from HuggingFace."
echo "      The frozen texturing denoiser (~2.7 GB) will be loaded from:"
echo "      microsoft/TRELLIS.2-4B/ckpts/tex_slat_flow_dit_1_3B_512_bf16"
echo ""

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

export TOKENIZERS_PARALLELISM=false
# For multi-node use torchrun / srun; here we default to single-node torchrun
export MASTER_PORT="${MASTER_PORT:-29500}"
export MASTER_ADDR="${MASTER_ADDR:-localhost}"

DATA_ARG="{\"ObjaverseXL_sketchfab\": {\"base\": \"$ROOT\", \"tex_latent\": \"$TEX_LATENT_DIR\", \"render_cond\": \"$RENDER_COND_DIR\"}}"

EXTRA_ARGS=()
if [[ -n "$WARM_CKPT" ]]; then
    EXTRA_ARGS+=(--resume "$WARM_CKPT")
fi

python train.py \
    --config "$CONFIG" \
    --output_dir "$OUTPUT_DIR" \
    --num_gpus "$NUM_GPUS" \
    --data_dir "$DATA_ARG" \
    "${EXTRA_ARGS[@]}" \
    "$@"

echo ""
echo "================================================================"
echo " Training COMPLETE"
echo " Checkpoints: $OUTPUT_DIR/ckpts/"
echo "================================================================"
