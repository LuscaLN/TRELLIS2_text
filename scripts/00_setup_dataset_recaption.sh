#!/usr/bin/env bash
# Stage 00 -- Setup dataset for recaptioning only
# Downloads ONLY
#   1. metadata.csv (from HuggingFace TRELLIS-500K dataset)
#   2. Renders: the conditional-view PNGs already rendered by the TRELLIS team
#
# This is MUCH faster than downloading full 3D objects + running Blender renders.
# If you need to train later, you'll need the full pipeline (dump_mesh, render_cond,
# encode_*, etc.). This script is only for the recaptioning step.
#
# Usage:
#   bash scripts/00_setup_dataset_recaption.sh
#
# Environment:
#   ROOT    -- where to save data (default: datasets/ObjaverseXL_sketchfab)

set -uo pipefail

ROOT="${DATA_ROOT:-datasets/ObjaverseXL_sketchfab}"
CONDA_ENV="${CONDA_ENV:-trellis2}"
NUM_WORKERS="${NUM_WORKERS:-4}"

echo "==============================================="
echo " TRELLIS 2 -- Setup Dataset (Recaption Only)"
echo " Root: $ROOT"
echo "==============================================="

mkdir -p "$ROOT"

# ---------------------------------------------------------------
# Step 1: Download metadata.csv from HuggingFace
# ---------------------------------------------------------------
if [ -f "$ROOT/metadata.csv" ]; then
    echo "[setup] metadata.csv already exists, skipping download"
else
    echo "[setup] Downloading metadata.csv from HuggingFace ..."
    python -c "
import pandas as pd
url = 'hf://datasets/JeffreyXiang/TRELLIS-500K/ObjaverseXL_sketchfab.csv'
df = pd.read_csv(url)
print(f'[setup] Downloaded {len(df):,} rows')
df.to_csv('$ROOT/metadata.csv', index=False)
print(f'[setup] Saved to $ROOT/metadata.csv')
"
fi

# ---------------------------------------------------------------
# Step 2: Download pre-rendered conditional images from HuggingFace
# ---------------------------------------------------------------
RENDERS_DIR="$ROOT/renders_cond"
if [ -d "$RENDERS_DIR" ] && [ "$(ls -A "$RENDERS_DIR" 2>/dev/null | wc -l)" -gt 0 ]; then
    echo "[setup] renders_cond/ already exists with data, skipping"
else
    echo "[setup] Downloading pre-rendered conditional views ..."
    mkdir -p "$RENDERS_DIR"
    python -c "
import os
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from huggingface_hub import hf_hub_download, list_repo_files

root = '$ROOT'
renders_dir = Path('$RENDERS_DIR')
print('[setup] Listing files in huggingface repo ...')
files = list(list_repo_files('JeffreyXiang/TRELLIS-500K', repo_type='dataset'))
render_files = [f for f in files if f.startswith('renders_cond/') and f.endswith('.png')]
print(f'[setup] Found {len(render_files):,} render files')

metadata = pd.read_csv(f'{root}/metadata.csv')
sha_set = set(metadata['sha256'].tolist())
limit = 0
count = 0
for f in tqdm(render_files, desc='Downloading renders'):
    sha = f.split('/')[1]
    if sha not in sha_set:
        continue
    out_path = renders_dir / sha / os.path.basename(f)
    out_path.parent.mkdir(exist_ok=True)
    if out_path.exists():
        continue
    try:
        path = hf_hub_download('JeffreyXiang/TRELLIS-500K', f, repo_type='dataset', local_dir=root, local_dir_use_symlinks=False)
        count += 1
    except Exception as e:
        print(f'WARN: failed to download {f}: {e}')
    limit += 1
    if limit > 50000:  # safety break for testing; remove for full dataset
        print('[setup] Stopping at 50k files (remove limit for full download)')
        break
print(f'[setup] Downloaded {count} new render files')
"
fi

# ---------------------------------------------------------------
# Step 3: Build metadata (merge any new records)
# ---------------------------------------------------------------
if [ -f "$ROOT/metadata.csv" ]; then
    echo "[setup] Running build_metadata.py ..."
    python data_toolkit/build_metadata.py ObjaverseXL_sketchfab --root "$ROOT"
fi

echo ""
echo "==============================================="
echo " Dataset setup COMPLETE"
echo " Metadata : $ROOT/metadata.csv"
echo " Renders  : $ROOT/renders_cond/"
echo ""
echo " Next steps:"
echo "   1. Test API  : python tests/test_api_vlm.py"
echo "   2. Recaption : bash scripts/22_recaption_api.sh"
echo "==============================================="
