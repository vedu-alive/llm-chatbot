"""Image generation for the chatbot's generate_image tool.

Primary: Cloudflare Workers AI, FLUX.1 [schnell] (free daily allowance; needs
CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN). Fallback: Pollinations' keyless
endpoint, which is rate-limited and only works intermittently.

Images are saved to IMAGE_DIR and referenced by id, so only a short id (never the
image bytes) goes through the LLM conversation.
"""
import base64
import os
import random
import re
import uuid
from pathlib import Path
from urllib.parse import quote

import requests

IMAGE_DIR = Path(os.getenv("IMAGE_DIR", Path(__file__).resolve().parent / "data" / "images"))
CLOUDFLARE_IMAGE_MODEL = os.getenv("CLOUDFLARE_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell")
IMAGE_STEPS = int(os.getenv("IMAGE_STEPS", "4"))  # FLUX.1 schnell: 1-8, more steps use more of the free allowance

IMAGE_ID_PATTERN = re.compile(r"img_[0-9a-f]{32}")
_MIME_BY_EXT = {".jpg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


def _extension_for(data: bytes) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return ".jpg"


def _cloudflare(prompt: str, account_id: str, token: str) -> bytes:
    response = requests.post(
        f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{CLOUDFLARE_IMAGE_MODEL}",
        headers={"Authorization": f"Bearer {token}"},
        json={"prompt": prompt, "steps": IMAGE_STEPS, "seed": random.randint(1, 2**31 - 1)},
        timeout=120,
    )
    if not response.ok:
        raise RuntimeError(f"Cloudflare {response.status_code}: {response.text[:300]}")
    if response.headers.get("content-type", "").startswith("image/"):
        return response.content
    image_b64 = (response.json().get("result") or {}).get("image")
    if not image_b64:
        raise RuntimeError(f"Cloudflare returned no image: {response.text[:300]}")
    return base64.b64decode(image_b64)


def _pollinations(prompt: str) -> bytes:
    response = requests.get(
        f"https://image.pollinations.ai/prompt/{quote(prompt, safe='')}",
        params={"width": 1024, "height": 1024, "nologo": "true", "seed": random.randint(1, 2**31 - 1)},
        timeout=120,
    )
    if not response.ok or not response.headers.get("content-type", "").startswith("image/"):
        raise RuntimeError(f"Pollinations {response.status_code}: {response.text[:200]}")
    return response.content


def generate(prompt: str) -> dict:
    """Generate an image, save it, and return {"image_id", "provider"}. Raises if every provider fails."""
    errors = []
    account_id, token = os.getenv("CLOUDFLARE_ACCOUNT_ID"), os.getenv("CLOUDFLARE_API_TOKEN")
    providers = []
    if account_id and token:
        providers.append(("cloudflare-flux-1-schnell", lambda: _cloudflare(prompt, account_id, token)))
    providers.append(("pollinations", lambda: _pollinations(prompt)))

    for name, run in providers:
        try:
            data = run()
            image_id = f"img_{uuid.uuid4().hex}"
            IMAGE_DIR.mkdir(parents=True, exist_ok=True)
            (IMAGE_DIR / f"{image_id}{_extension_for(data)}").write_bytes(data)
            return {"image_id": image_id, "provider": name}
        except Exception as exc:
            print(f"[image] {name} failed: {exc}")
            errors.append(f"{name}: {exc}")
    raise RuntimeError("; ".join(errors))


def load(image_id: str) -> tuple[bytes, str, str] | None:
    """Return (bytes, mime type, file name) for a saved image, or None if it no longer exists."""
    if not IMAGE_ID_PATTERN.fullmatch(image_id or ""):
        return None
    for ext, mime in _MIME_BY_EXT.items():
        path = IMAGE_DIR / f"{image_id}{ext}"
        if path.exists():
            return path.read_bytes(), mime, path.name
    return None
