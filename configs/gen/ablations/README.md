# Flow-model ablations (unified 14-block DiT)

- **`slat/`** — `ElasticSLatFlowModel` (shape SLat), configs **A0–A6**.  
  Train: `bash scripts/16_ablations_slat.sh`  
  Dataset: ObjaverseXL_sketchfab with `shape_latents/.../512` + `renders_cond`.

- **`ss/`** — `ElasticSparseStructureFlowModel`, configs **B0–B6**.  
  Train: `bash scripts/17_ablations_ss.sh`  
  Same dataset root + `ss_latents/ss_enc_conv3d_16l8_fp16_64` (run `scripts/12d_encode_ss_latent_10k.sh` after the 10k build).

All A* and B* configs share **`num_blocks: 14`** and the same width/heads; only reuse schedule, patch mixer, and `mask_ratio` / batch size differ.

Legacy **`E*.json`** files in the parent folder are kept for reference but are **not** part of this unified grid.

Evaluation: `python evaluate_ablations.py --results_dir results/ablations/slat --model_type slat`
