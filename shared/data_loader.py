"""Load designer data from solution JSON files."""
import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = _ROOT / "User_Modeling" / "profiling" / "banners_advertisements_solutions.json"
ASSETS_MAPPING_PATH = _ROOT / "User_Modeling" / "profiling" / "assets_generation" / "mapping.json"
ASSETS_DIR = _ROOT / "User_Modeling" / "profiling" / "assets_generation"
TESTING_DIR = _ROOT / "User_Modeling" / "resampling" / "testing"

LAYERS = ["L0_intent", "L1_theme_style", "L2_core_elements", "L3_decoration", "L4_layout", "L5_personal"]


def _flatten_entry(entry, entry_idx, source_json_name=None):
    """Flatten one top-level entry into a list of per-designer dicts."""
    designers = []
    for designer in entry["designer_solutions"]:
        designers.append({
            "entry_idx":       entry_idx,
            "source_json":     source_json_name or "",
            "category":        entry["category"],
            "type":            entry["type"],
            "spec":            entry["spec"],
            "detail":          entry["detail"],
            "designer_id":     designer["designer_id"],
            "archetype":       designer["archetype"],
            "persona":         designer["persona"],
            "design":          designer["design"],
        })
    return designers


def load_designers(json_path=None, max_entries=6):
    """
    Return a flat list of designer dicts (30 total for max_entries=6).
    Each dict: entry_idx, source_json, category, type, spec, detail,
               designer_id, archetype, persona, design.
    """
    path = Path(json_path) if json_path else DATA_PATH
    with open(path) as f:
        data = json.load(f)
    source_name = path.name
    designers = []
    for entry_idx, entry in enumerate(data[:max_entries]):
        designers.extend(_flatten_entry(entry, entry_idx, source_name))
    return designers


def load_testing_entry(json_path, entry_idx=0):
    """
    Load all designers for a single entry from a resampled testing JSON.
    Returns a list of designer dicts (one per designer in that entry).
    """
    path = Path(json_path)
    with open(path) as f:
        data = json.load(f)
    if entry_idx >= len(data):
        raise ValueError(f"entry_idx={entry_idx} out of range (file has {len(data)} entries)")
    return _flatten_entry(data[entry_idx], entry_idx, path.name)


def get_intents(design, labels=None):
    """
    Return all intent items across all layers, optionally filtered by label list.
    Each item: dimension, choice, label, asset, layer.
    labels=None returns ALL intents (explicit + latent + creative).
    """
    result = []
    for layer in LAYERS:
        for item in design.get(layer, []):
            if labels is None or item["label"] in labels:
                result.append({**item, "layer": layer})
    return result


def load_assets_mapping(path=None):
    p = Path(path) if path else ASSETS_MAPPING_PATH
    with open(p) as f:
        return json.load(f)
