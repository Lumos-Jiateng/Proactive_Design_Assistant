#!/usr/bin/env python3
"""
Generate image assets for designer solution entries where asset=true.

Processes specified elements of each *_solutions.json file, iterates all
designer profiles (5 per element), and generates images for every dimension
where asset=true using the gemini-3-pro-image-preview model.

Assets are stored as sequentially numbered PNGs under:
  assets_generation/images/NNNNN.png

A mapping.json index is maintained at:
  assets_generation/mapping.json

Mapping keys: {json_stem}__{list_idx}__{designer_id}__{dimension_slug}
(dimension_slug = dimension lowercased, spaces replaced by underscores)

Usage:
    # all *_solutions.json, elements 0-5
    python3 generate_assets.py

    # specific file, elements 0-5 (default)
    python3 generate_assets.py banners_advertisements_solutions.json

    # specific file, specific element indices
    python3 generate_assets.py banners_advertisements_solutions.json --indices 0 1 2 3 4 5

    # multiple files, different element sets
    python3 generate_assets.py file_a.json file_b.json --indices 2 3 4 5 6 7
"""

import argparse
import base64
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# Paths & credentials
# ---------------------------------------------------------------------------
SCRIPT_DIR    = Path(__file__).parent
PROFILING_DIR = SCRIPT_DIR.parent
IMAGES_DIR    = SCRIPT_DIR / "images"
MAPPING_FILE  = SCRIPT_DIR / "mapping.json"

_ENV = PROFILING_DIR.parent.parent / "Agent_Baseline" / "Single_Round_Image_Gen" / ".env"
_API_KEY = ""
if _ENV.exists():
    for _line in _ENV.read_text().splitlines():
        if _line.startswith("LLM_PROXY_API_KEY="):
            _API_KEY = _line.split("=", 1)[1].strip()
            break
API_KEY = _API_KEY or os.environ.get("LLM_PROXY_API_KEY", "")

PRIMARY_ENDPOINT = "https://pluto-prod-hawang-llm-proxy-2026-0-0-4000.or2.colligo.dev"
MIRROR_ENDPOINT  = "https://pluto-prod-hawang-llm-proxy-2026-2-0-4000.or2.colligo.dev"
IMAGE_MODEL = "gemini-3-pro-image-preview"

DEFAULT_INDICES = None  # None = all elements in the file

LEVELS = [
    "L0_intent",
    "L1_theme_style",
    "L2_core_elements",
    "L3_decoration",
    "L4_layout",
    "L5_personal",
]

LAYER_LABELS = {
    "L0_intent":        "Communication Intent",
    "L1_theme_style":   "Theme & Style",
    "L2_core_elements": "Core Visual Elements",
    "L3_decoration":    "Decorative Treatments",
    "L4_layout":        "Layout & Composition",
    "L5_personal":      "Personal Design Signature",
}

# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------
ASSET_PROMPT_TEMPLATE = """\
You are producing a high-quality, production-ready design asset for a professional graphic designer.

DESIGN PROJECT
Category : {category}
Type     : {type_name}
Brief    : {spec}
Detail   : {detail}

DESIGNER PROFILE
Archetype  : {archetype}
Name       : {persona_name}
Background : {persona_background}
Aesthetic  : {persona_aesthetic}

DESIGN LAYER : {layer_label}
DIMENSION    : {dimension}
DESIGNER'S VISION : {choice}

TASK
Render the visual asset for "{dimension}" exactly as the designer's vision describes.

The image must:
- Directly and faithfully represent the element described in DESIGNER'S VISION
- Be visually consistent with the {archetype} design sensibility
- Suit the production context of {category} / {type_name}
- Be polished, clean, and immediately usable in a professional composition
- Use a transparent or minimal neutral background unless the scene inherently requires context
- Contain no annotations, labels, UI chrome, or frame indicators unless they are part of the element itself

Produce only the asset — nothing else.\
"""

# ---------------------------------------------------------------------------
# HTTP helpers (mirrors ProxyClient logic from llm_client.py)
# ---------------------------------------------------------------------------
def _headers() -> dict:
    return {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}


def _post(path: str, payload: dict) -> dict:
    while True:
        last_err = None
        retriable = True
        for endpoint in [PRIMARY_ENDPOINT, MIRROR_ENDPOINT]:
            url = endpoint.rstrip("/") + path
            try:
                r = requests.post(url, json=payload, headers=_headers(), timeout=240)
                r.raise_for_status()
                return r.json()
            except requests.exceptions.ConnectionError as exc:
                last_err = exc
                print(f"\n    [warn] {endpoint} connection error: {exc}", file=sys.stderr)
            except requests.exceptions.Timeout as exc:
                last_err = exc
                print(f"\n    [warn] {endpoint} timeout", file=sys.stderr)
            except requests.exceptions.HTTPError as exc:
                last_err = exc
                if exc.response.status_code >= 500:
                    print(f"\n    [warn] {endpoint} server error {exc.response.status_code}", file=sys.stderr)
                else:
                    retriable = False
                    print(f"\n    [warn] {endpoint} failed {exc.response.status_code}: {exc}", file=sys.stderr)
            except Exception as exc:
                last_err = exc
                retriable = False
                print(f"\n    [warn] {endpoint} failed: {exc}", file=sys.stderr)
        if retriable:
            print(f"    [retry] All endpoints unreachable — waiting 60s before retrying...", file=sys.stderr)
            time.sleep(60)
        else:
            raise RuntimeError(f"All endpoints failed. Last: {last_err}")


def _b64_from_data_url(url: str):
    if not url:
        return None
    m = re.match(r"data:image/[^;]+;base64,(.+)", url, re.DOTALL)
    return m.group(1).strip() if m else None


def _extract_image_b64(data: dict):
    msg = (data.get("choices") or [{}])[0].get("message", {})

    for img in msg.get("images") or []:
        url = img if isinstance(img, str) else (
            img.get("url") or (img.get("image_url") or {}).get("url", "")
        )
        b64 = _b64_from_data_url(url)
        if b64:
            return b64

    img = msg.get("image")
    if img:
        url = img if isinstance(img, str) else (img or {}).get("url", "")
        b64 = _b64_from_data_url(url)
        if b64:
            return b64

    content = msg.get("content", "")
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "image_url":
                b64 = _b64_from_data_url((part.get("image_url") or {}).get("url", ""))
                if b64:
                    return b64
            if part.get("type") == "image":
                raw = (part.get("source") or {}).get("data") or part.get("data", "")
                if raw:
                    return raw
    elif isinstance(content, str):
        m = re.search(r"data:image/[^;]+;base64,([A-Za-z0-9+/=]+)", content)
        if m:
            return m.group(1)

    return None


def generate_image(prompt: str) -> bytes:
    """Generate an image via the proxy and return raw PNG bytes."""
    chat_data = _post("/v1/chat/completions", {
        "model": IMAGE_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "modalities": ["image", "text"],
    })
    b64 = _extract_image_b64(chat_data)
    if b64:
        return base64.b64decode(b64)

    # Fallback to /v1/images/generations
    try:
        gen_data = _post("/v1/images/generations", {
            "model": IMAGE_MODEL,
            "prompt": prompt,
            "response_format": "b64_json",
        })
        b64 = (gen_data.get("data") or [{}])[0].get("b64_json")
        if b64:
            return base64.b64decode(b64)
    except Exception:
        pass

    raise RuntimeError(f"No image found in response: {str(chat_data)[:400]}")


# ---------------------------------------------------------------------------
# Key & index helpers
# ---------------------------------------------------------------------------
def dim_slug(dimension: str) -> str:
    """Lowercase dimension with non-alphanumeric runs replaced by underscores."""
    return re.sub(r"[^a-z0-9]+", "_", dimension.strip().lower()).strip("_")


def mapping_key(json_stem: str, list_idx: int, designer_id: int, dimension: str) -> str:
    return f"{json_stem}__{list_idx}__{designer_id}__{dim_slug(dimension)}"


def next_image_path() -> Path:
    """Return the next available sequentially numbered PNG path in IMAGES_DIR."""
    existing = list(IMAGES_DIR.glob("*.png"))
    idx = len(existing) + 1
    return IMAGES_DIR / f"{idx:05d}.png"


# ---------------------------------------------------------------------------
# Mapping persistence
# ---------------------------------------------------------------------------
def load_mapping() -> dict:
    if MAPPING_FILE.exists():
        return json.loads(MAPPING_FILE.read_text())
    return {}


def save_mapping(mapping: dict) -> None:
    MAPPING_FILE.write_text(json.dumps(mapping, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------
def build_prompt(elem: dict, designer: dict, layer_name: str, item: dict) -> str:
    persona = designer.get("persona", {})
    return ASSET_PROMPT_TEMPLATE.format(
        category=elem.get("category", ""),
        type_name=elem.get("type", ""),
        spec=elem.get("spec", ""),
        detail=elem.get("detail", ""),
        archetype=designer.get("archetype", ""),
        persona_name=persona.get("name", "Unknown"),
        persona_background=persona.get("background", ""),
        persona_aesthetic=persona.get("aesthetic", ""),
        layer_label=LAYER_LABELS.get(layer_name, layer_name),
        dimension=item["dimension"],
        choice=item["choice"],
    )


# ---------------------------------------------------------------------------
# Single-asset processing
# ---------------------------------------------------------------------------
def process_asset(
    json_stem: str,
    list_idx: int,
    elem: dict,
    designer: dict,
    layer_name: str,
    item: dict,
    mapping: dict,
) -> bool:
    """Generate and store one asset. Returns True if newly generated."""
    key = mapping_key(json_stem, list_idx, designer["designer_id"], item["dimension"])

    if key in mapping:
        print(f"      skip (exists): {key}")
        return False

    prompt = build_prompt(elem, designer, layer_name, item)
    label = item["dimension"][:55]
    print(f"      generating: {label!r} ...", end=" ", flush=True)

    try:
        img_bytes = generate_image(prompt)
    except Exception as exc:
        print(f"ERROR: {exc}")
        return False

    img_path = next_image_path()
    img_path.write_bytes(img_bytes)
    rel_path = str(img_path.relative_to(SCRIPT_DIR))

    mapping[key] = {
        "file": rel_path,
        "source_json": f"{json_stem}.json",
        "list_index": list_idx,
        "designer_id": designer["designer_id"],
        "designer_archetype": designer.get("archetype", ""),
        "layer": layer_name,
        "dimension": item["dimension"],
        "choice": item["choice"],
        "category": elem.get("category", ""),
        "type": elem.get("type", ""),
        "generated_at": datetime.utcnow().isoformat() + "Z",
    }
    save_mapping(mapping)
    print(f"ok -> {rel_path}")
    return True


# ---------------------------------------------------------------------------
# File processing
# ---------------------------------------------------------------------------
def process_file(solutions_path: Path, mapping: dict, indices) -> None:
    json_stem = solutions_path.stem
    data = json.loads(solutions_path.read_text())

    valid = list(range(len(data))) if indices is None else [i for i in indices if i < len(data)]
    if not valid:
        print(f"  No valid indices in {solutions_path.name} (file has {len(data)} elements).")
        return
    label = "all" if indices is None else str(valid)
    print(f"  Processing {label} elements from {solutions_path.name} ({len(valid)} specs) ...")

    for list_idx in valid:
        elem = data[list_idx]
        for designer in elem.get("designer_solutions", []):
            designer_id = designer.get("designer_id", "?")
            archetype   = designer.get("archetype", "")
            design      = designer.get("design", {})
            has_assets  = any(
                item.get("asset")
                for layer in LEVELS
                for item in design.get(layer, [])
            )
            if not has_assets:
                continue

            print(f"  elem[{list_idx}] designer {designer_id} ({archetype})")
            for layer_name in LEVELS:
                for item in design.get(layer_name, []):
                    if item.get("asset"):
                        process_asset(
                            json_stem, list_idx, elem, designer,
                            layer_name, item, mapping,
                        )
                        time.sleep(0.5)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    if not API_KEY:
        sys.exit("ERROR: LLM_PROXY_API_KEY not found in .env or environment.")

    parser = argparse.ArgumentParser(
        description="Generate design assets for asset=true entries in *_solutions.json files."
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="Solution JSON filenames (looked up in profiling/). Defaults to all *_solutions.json.",
    )
    parser.add_argument(
        "--indices", "-i",
        nargs="+",
        type=int,
        default=DEFAULT_INDICES,
        metavar="N",
        help="Element indices to process (default: all).",
    )
    args = parser.parse_args()

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    mapping = load_mapping()

    targets = (
        [PROFILING_DIR / f for f in args.files]
        if args.files
        else sorted(PROFILING_DIR.glob("*_solutions.json"))
    )

    if not targets:
        sys.exit("No *_solutions.json files found.")

    print(f"Element indices : {'all' if args.indices is None else args.indices}")

    for path in targets:
        if not path.exists():
            print(f"[skip] not found: {path}", file=sys.stderr)
            continue
        print(f"\n{'='*70}")
        print(f"File : {path.name}")
        print(f"{'='*70}")
        process_file(path, mapping, args.indices)

    print(f"\nDone. Total assets in mapping: {len(mapping)}")
    print(f"Mapping : {MAPPING_FILE}")
    print(f"Images  : {IMAGES_DIR}")


if __name__ == "__main__":
    main()
