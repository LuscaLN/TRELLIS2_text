import os
import sys
import argparse
import base64
import time
from pathlib import Path
from io import BytesIO

import pandas as pd
from PIL import Image


BASE_URL = os.environ.get("VLM_BASE_URL", "http://200.137.197.131:60002/v1")
API_KEY = os.environ.get("VLM_API_KEY", "NINGUEM-TA-PURO-2K26")
MODEL_NAME = os.environ.get("VLM_MODEL", "kimi-k26")


def image_to_base64(image_path: str) -> str:
    with Image.open(image_path).convert("RGB") as img:
        buf = BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")


def describe_with_vlm(image_paths, prompt):
    try:
        from openai import OpenAI
        client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    except ImportError:
        import requests
        return _describe_with_requests(image_paths, prompt)

    content = []
    for p in image_paths:
        b64 = image_to_base64(p)
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"}
        })
    content.append({"type": "text", "text": prompt})

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": content}],
        temperature=0.2,
        max_tokens=80,
    )
    return response.choices[0].message.content.strip()


def _describe_with_requests(image_paths, prompt):
    import requests, json as jjson
    content = []
    for p in image_paths:
        b64 = image_to_base64(p)
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"}
        })
    content.append({"type": "text", "text": prompt})

    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.2,
        "max_tokens": 80,
    }
    resp = requests.post(f"{BASE_URL}/chat/completions", headers=headers, json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


def select_images(render_dir: Path, n: int = 2):
    files = sorted(render_dir.glob("*.png"))
    if not files:
        return []
    step = max(1, len(files) // n)
    return [str(files[i * step]) for i in range(min(n, len(files)))]


def main():
    parser = argparse.ArgumentParser(description="Re-caption dataset via remote VLM API")
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--images_per_asset", type=int, default=1, help="1 or 2 renders to send")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sleep", type=float, default=0.1)
    args = parser.parse_args()

    root = Path(args.root)
    meta = root / "metadata.csv"
    render_dir = root / "renders_cond"
    out_dir = root / "caption_finetuned" / "new_records"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not meta.exists():
        print(f"[recaption] metadata.csv not found: {meta}")
        sys.exit(1)

    df = pd.read_csv(meta)
    original_len = len(df)

    # Filter keywords for priority processing
    keywords = ["number", "logo", "letter", "symbol", "writing", "text", "digits", "sign", "plate", "license"]
    if "captions" in df.columns:
        mask = df["captions"].fillna("").str.lower().str.contains("|".join(keywords))
        df_match = df[mask].copy()
        df_rest = df[~mask].copy()
        print(f"[recaption] {len(df_match)} priority assets (matched keywords), {len(df_rest)} remaining")
    else:
        print(f"[recaption] No captions column, processing all {len(df)} assets")
        df_match = df
        df_rest = pd.DataFrame(columns=df.columns)

    # Shard each subset
    def shard(subdf, idx):
        return subdf.iloc[idx::args.world_size].reset_index(drop=True)

    df_match = shard(df_match, args.rank)
    df_rest = shard(df_rest, args.rank)

    # Join: process priorities first, then remaining
    df_to_process = pd.concat([df_match, df_rest], ignore_index=True)
    if args.limit:
        df_to_process = df_to_process.head(args.limit)
    total = len(df_to_process)
    print(f"[recaption] Rank {args.rank}/{args.world_size}: {total} assets assigned (rank {args.rank} slice)")

    prompt = (
        "Look at the 3D-rendered object image(s). Give me: "
        "1) A very short general description of the object (2-5 words). "
        "2) The single most striking fine-grained detail visible in the image "
        "(e.g. exact color, number, symbol, text, material). "
        "Respond ONLY in English. Format exactly as follows, nothing else:\n"
        "General: <short description>\n"
        "Detail: <fine-grained detail>"
    )

    results = []
    for i, row in df_to_process.iterrows():
        sha = row["sha256"]
        imgs = select_images(render_dir / sha, n=args.images_per_asset)
        if not imgs:
            results.append({"sha256": sha, "caption_finetuned": row.get("captions", "")})
            continue
        try:
            text = describe_with_vlm(imgs, prompt)
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            general = ""
            detail = ""
            for ln in lines:
                if ln.lower().startswith("general:"):
                    general = ln.split(":", 1)[1].strip()
                elif ln.lower().startswith("detail:"):
                    detail = ln.split(":", 1)[1].strip()
            if general and detail:
                caption = f"{general}. {detail}"
            elif general:
                caption = general
            elif detail:
                caption = detail
            else:
                caption = text
        except Exception as exc:
            print(f"[recaption] ERR {sha}: {exc}")
            caption = row.get("captions", "")
        results.append({"sha256": sha, "caption_finetuned": caption})

        if i % 50 == 0:
            print(f"[recaption] Rank {args.rank}: {i}/{total} done")
        if args.sleep > 0:
            time.sleep(args.sleep)

    out_file = out_dir / f"part_{args.rank:04d}_of_{args.world_size:04d}.csv"
    pd.DataFrame(results).to_csv(out_file, index=False)
    print(f"[recaption] Saved {len(results)} captions to {out_file}")


if __name__ == "__main__":
    main()
