"""
Re-caption dataset with a VLM (Kimi-VL 2.6 or compatible instruct vision model).

Usage:
    python data_toolkit/recaption.py \
        --root datasets/ObjaverseXL_sketchfab \
        --rank 0 --world_size 1 \
        --vlm_model moonshotai/Kimi-VL-A3B-Instruct-2.6 \
        --filter_keywords "number,logo,letter,symbol,writing,text"

Produces `caption_finetuned/part_{rank:04d}_of_{world_size:04d}.csv` which can be
merged into metadata.csv via `build_metadata.py`.
"""

import os
import sys
import argparse
import warnings
from pathlib import Path

import pandas as pd
from PIL import Image


# ---------------------------------------------------------------------------
# Prompt template (Kimi-VL / generic instruct VLM)
# ---------------------------------------------------------------------------
RECAPTION_PROMPT = (
    "You are given a render of a 3D object and an existing short caption.\n"
    "Rewrite the caption (<=40 words) emphasizing fine-grained details "
    "visible in the image: numbers, symbols, text, exact colors, materials, "
    "and salient parts. Do not invent details not in the render.\n"
    "Output a single sentence in English.\n"
    "Original caption: {orig}"
)


def load_vlm_model(model_name: str):
    """Load a vision-language model for caption re-writing."""
    try:
        from transformers import AutoModelForVision2Seq, AutoProcessor
    except ImportError as exc:
        raise ImportError(
            "transformers>=4.40 is required for VLM captioning.  "
            "Install: pip install \"transformers>=4.40\""
        ) from exc

    print(f"[recaption] Loading VLM: {model_name} ...", flush=True)

    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype="auto",
        device_map="auto",
    )
    model.eval()
    return model, processor


def select_representative_images(render_dir: Path, n: int = 2):
    """Pick n evenly-spaced renders from an asset's render directory."""
    files = sorted(render_dir.glob("*.png"))
    if not files:
        return []
    step = max(1, len(files) // n)
    chosen = [files[i * step] for i in range(min(n, len(files)))]
    return chosen


def recaption_asset(row, render_dir: Path, model, processor, max_new_tokens: int = 128):
    """Re-caption a single asset using representative renders."""
    sha = row["sha256"]
    orig = row.get("captions", "")
    asset_render_dir = render_dir / sha
    images = select_representative_images(asset_render_dir, n=2)
    if not images:
        return sha, orig  # fallback to original caption

    pil_images = [Image.open(p).convert("RGB") for p in images]
    prompt = RECAPTION_PROMPT.format(orig=orig)

    # Generic instruct-VLM formatting (Kimi-VL compatible)
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
    ]
    # If multiple images, repeat user messages
    if len(pil_images) > 1:
        messages = [
            {"role": "user", "content": [{"type": "image"}]},
            {"role": "user", "content": [{"type": "image"}]},
            {"role": "user", "content": [{"type": "text", "text": prompt}]},
        ]

    text_input = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(
        text=text_input,
        images=pil_images,
        return_tensors="pt",
    ).to(model.device)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    # Decode only the newly generated tokens
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    new_caption = processor.decode(new_tokens, skip_special_tokens=True).strip()
    return sha, new_caption


def main():
    parser = argparse.ArgumentParser(description="Re-caption dataset with a VLM (Kimi-VL 2.6)")
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--vlm_model", type=str, default="moonshotai/Kimi-VL-A3B-Instruct-2.6")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument(
        "--filter_keywords", type=str, default="number,logo,letter,symbol,writing,text",
        help="Comma-separated keywords to filter assets by original caption.",
    )
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size for VLM generation (if supported)")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    root = Path(args.root)
    metadata_path = root / "metadata.csv"
    render_dir = root / "renders_cond"
    output_dir = Path(args.output_dir) if args.output_dir else root / "caption_finetuned"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not metadata_path.exists():
        print(f"[recaption] metadata.csv not found at {metadata_path}")
        sys.exit(1)

    df = pd.read_csv(metadata_path)
    if "sha256" not in df.columns:
        print("[recaption] metadata.csv missing sha256 column")
        sys.exit(1)

    # Optional: filter by keywords in original captions
    keywords = [k.strip().lower() for k in args.filter_keywords.split(",") if k.strip()]
    if keywords and "captions" in df.columns:
        mask = df["captions"].fillna("").str.lower().str.contains("|".join(keywords))
        df = df[mask]
        print(f"[recaption] Filtered to {len(df)} assets matching keywords: {keywords}")
    else:
        print(f"[recaption] Processing {len(df)} assets")

    # Shard by rank / world_size
    df = df.iloc[args.rank :: args.world_size].reset_index(drop=True)
    print(f"[recaption] Rank {args.rank}/{args.world_size}: {len(df)} assets assigned")

    # Load model
    model, processor = load_vlm_model(args.vlm_model)

    results = []
    for idx, row in df.iterrows():
        if idx % 100 == 0:
            print(f"[recaption] Rank {args.rank}: {idx}/{len(df)} ...", flush=True)
        try:
            sha, caption = recaption_asset(row, render_dir, model, processor, args.max_new_tokens)
            results.append({"sha256": sha, "caption_finetuned": caption})
        except Exception as exc:
            print(f"[recaption] WARN: failed on {row.get('sha256')}: {exc}", flush=True)
            results.append({
                "sha256": row.get("sha256"),
                "caption_finetuned": row.get("captions", ""),
            })

    out_file = output_dir / f"part_{args.rank:04d}_of_{args.world_size:04d}.csv"
    pd.DataFrame(results).to_csv(out_file, index=False)
    print(f"[recaption] Rank {args.rank}: saved {len(results)} rows to {out_file}")


if __name__ == "__main__":
    main()
