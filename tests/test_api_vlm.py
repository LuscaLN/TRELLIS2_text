"""
Quick smoke-test for the remote VLM API.

Usage:
    # 1. Set your image path below (edit IMAGE_PATH)
    # 2. Run:
    python tests/test_api_vlm.py

Expected output: the model's description of the image in English.
"""

import os
import base64
import json
from pathlib import Path
from io import BytesIO

try:
    from PIL import Image
except ImportError:
    print("[ERROR] Pillow is required. Install: pip install Pillow")
    raise

# -----------------------------------------------------------------------------
# CONFIGURATION -- edit these if your server details differ
# -----------------------------------------------------------------------------
BASE_URL = os.environ.get("VLM_BASE_URL", "http://200.137.197.131:60002/v1")
API_KEY = os.environ.get("VLM_API_KEY", "NINGUEM-TA-PURO-2K26")
MODEL_NAME = os.environ.get("VLM_MODEL", "kimi-k26")

# ---------------------------------------------------------------------------
# EDIT THIS: path to any image on your machine (PNG/JPG)
# ---------------------------------------------------------------------------
IMAGE_PATH = Path(r"C:\path\to\your\test\image.png")
# Example: IMAGE_PATH = Path(r"D:\Users\MyUser\Pictures\toy_car.png")
# ---------------------------------------------------------------------------


def image_to_base64(image_path: str) -> str:
    with Image.open(image_path).convert("RGB") as img:
        buf = BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")


def call_api_openai(images, prompt: str):
    """Call using the openai SDK (preferred)."""
    try:
        from openai import OpenAI
    except ImportError:
        return None, "openai SDK not installed (pip install openai)"

    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

    content = []
    for img_b64 in images:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{img_b64}"}
        })
    content.append({"type": "text", "text": prompt})

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": content}],
        temperature=0.2,
        max_tokens=80,
    )
    return response.choices[0].message.content.strip(), None


def call_api_requests(images, prompt: str):
    """Fallback using raw requests."""
    import requests

    content = []
    for img_b64 in images:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{img_b64}"}
        })
    content.append({"type": "text", "text": prompt})

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.2,
        "max_tokens": 80,
    }

    resp = requests.post(
        f"{BASE_URL}/chat/completions",
        headers=headers,
        json=payload,
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip(), None


def main():
    if not IMAGE_PATH.exists():
        print("=" * 70)
        print("PLEASE EDIT THE IMAGE_PATH IN THIS SCRIPT BEFORE RUNNING.")
        print("=" * 70)
        print(f"\nCurrent path: {IMAGE_PATH}")
        print("Change it to point to any PNG/JPG on your machine.")
        print("\nExample:")
        print(r'    IMAGE_PATH = Path(r"D:\Users\Me\Pictures\toy_car.png")')
        return 1

    print("=" * 70)
    print(" TRELLIS 2 -- VLM API Smoke Test")
    print("=" * 70)
    print(f" Endpoint : {BASE_URL}")
    print(f" Model    : {MODEL_NAME}")
    print(f" Image    : {IMAGE_PATH}")
    print("=" * 70)

    print("\n[1/3] Encoding image to base64 ...")
    b64 = image_to_base64(str(IMAGE_PATH))
    print(f"       -> {len(b64):,} chars of base64")

    prompt = (
        "Describe this image in one sentence. Include the object type, its main color, "
        "and any visible numbers/symbols/text."
    )
    print(f"\n[2/3] Sending request ...")
    print(f"       Prompt: {prompt}")

    # Prefer openai SDK, fallback to requests
    result, err = call_api_openai([b64], prompt)
    if result is None:
        print(f"       openai SDK failed: {err}")
        print(f"       Trying raw requests ...")
        result, err = call_api_requests([b64], prompt)

    if result is None:
        print(f"\n[ERROR] API call failed: {err}")
        return 1

    print(f"\n[3/3] Response from {MODEL_NAME}:")
    print("-" * 70)
    print(result)
    print("-" * 70)
    print("\nIf you see a sensible description, the API is working correctly!")
    print("You can now run the recaptioning pipeline.")
    return 0


if __name__ == "__main__":
    exit(main())
