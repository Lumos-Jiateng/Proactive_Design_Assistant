"""Asset image retrieval helpers."""
import base64
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = _ROOT / "User_Modeling" / "profiling" / "assets_generation"


def _asset_key(source_json_name, entry_idx, designer_id, dimension):
    """Build the mapping key for a given asset dimension."""
    stem = Path(source_json_name).stem          # strip .json if present
    dim_key = dimension.replace(" ", "_")
    return f"{stem}__{entry_idx}__{designer_id}__{dim_key}"


def get_asset_path(mapping, entry_idx, designer_id, dimension,
                   assets_dir=None, source_json_name="banners_advertisements_solutions"):
    """Return absolute Path to the asset image, or None if not found."""
    base_dir = Path(assets_dir) if assets_dir else ASSETS_DIR
    key = _asset_key(source_json_name, entry_idx, designer_id, dimension)
    if key not in mapping:
        return None
    img_path = base_dir / mapping[key]["file"]
    return img_path if img_path.exists() else None


def get_asset_b64(mapping, entry_idx, designer_id, dimension,
                  assets_dir=None, source_json_name="banners_advertisements_solutions"):
    """Return base64-encoded PNG for a designer+dimension pair, or None."""
    path = get_asset_path(mapping, entry_idx, designer_id, dimension,
                          assets_dir, source_json_name)
    if path is None:
        return None
    return base64.b64encode(path.read_bytes()).decode()


def make_image_content_part(b64_data, media_type="image/png"):
    """Return an OpenAI-style content part for an image."""
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{media_type};base64,{b64_data}"},
    }
