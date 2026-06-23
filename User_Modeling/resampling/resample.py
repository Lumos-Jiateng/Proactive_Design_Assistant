#!/usr/bin/env python3
"""
resample.py

Reorganises the 8 solution JSON files into train/test splits with four
explicit-to-latent ratio variants each.

Output layout (under /resampling/):
  testing/                  ← first 4 alphabetical source files
    70_explicit/
    50_explicit/
    30_explicit/
    10_explicit/
  training/                 ← last 4 alphabetical source files
    70_explicit/
    50_explicit/
    30_explicit/
    10_explicit/

Rules
-----
- creative specs (~30%) are NEVER relabeled.
- explicit/latent specs are relabeled per-designer (across all layers) to
  hit the target fraction of the non-creative pool:
    70_explicit → 70 % of (explicit+latent) become explicit
    50_explicit → 50 %
    30_explicit → 30 %
    10_explicit → 10 %
- A fixed random seed is used for reproducibility.
"""

import copy
import json
import os
import random
from collections import defaultdict

# ── paths ────────────────────────────────────────────────────────────────────
SOURCE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "resampling")
)

# ── config ───────────────────────────────────────────────────────────────────
TARGETS = [0.70, 0.50, 0.30, 0.10]
FOLDER_NAMES = ["70_explicit", "50_explicit", "30_explicit", "10_explicit"]
SEED = 42


# ── helpers ──────────────────────────────────────────────────────────────────
def resample_data(data: list, target_explicit_ratio: float, seed: int) -> list:
    """Return deep copy of data with explicit/latent relabeled to target ratio."""
    data = copy.deepcopy(data)
    rng = random.Random(seed)

    for item in data:
        for ds in item.get("designer_solutions", []):
            # Collect all non-creative spec dicts across every layer for this designer
            nc_specs = [
                s
                for layer_specs in ds.get("design", {}).values()
                for s in layer_specs
                if s.get("label") != "creative"
            ]
            if not nc_specs:
                continue

            n_explicit = round(target_explicit_ratio * len(nc_specs))
            rng.shuffle(nc_specs)
            for i, spec in enumerate(nc_specs):
                spec["label"] = "explicit" if i < n_explicit else "latent"

    return data


def count_labels(data: list) -> dict:
    counts: dict = defaultdict(int)
    for item in data:
        for ds in item.get("designer_solutions", []):
            for layer_specs in ds.get("design", {}).values():
                for s in layer_specs:
                    counts[s.get("label", "unknown")] += 1
    return counts


def fmt_row(counts: dict) -> str:
    total = sum(counts.values())
    parts = [
        f"{lbl} {counts[lbl]:6d} ({100 * counts[lbl] / total:5.1f}%)"
        for lbl in ["explicit", "latent", "creative"]
    ]
    return "  |  ".join(parts) + f"  |  total {total}"


# ── split files ──────────────────────────────────────────────────────────────
all_files = sorted(
    f for f in os.listdir(SOURCE_DIR) if f.endswith("_solutions.json")
)
splits = {
    "testing": all_files[:4],
    "training": all_files[4:],
}

print("Source files (sorted):")
for i, f in enumerate(all_files):
    tag = "testing " if i < 4 else "training"
    print(f"  [{tag}] {f}")

# ── main loop ────────────────────────────────────────────────────────────────
per_folder_agg: dict = {}   # split → folder → aggregated counts

for split_name, split_files in splits.items():
    per_folder_agg[split_name] = {}
    for folder_name, target in zip(FOLDER_NAMES, TARGETS):
        out_dir = os.path.join(OUTPUT_DIR, split_name, folder_name)
        os.makedirs(out_dir, exist_ok=True)
        agg: dict = defaultdict(int)

        print(f"\n── {split_name}/{folder_name}  (target explicit = {target:.0%} of non-creative) ──")
        for fname in split_files:
            src_path = os.path.join(SOURCE_DIR, fname)
            with open(src_path) as fh:
                data = json.load(fh)

            resampled = resample_data(data, target, seed=SEED)

            dst_path = os.path.join(out_dir, fname)
            with open(dst_path, "w") as fh:
                json.dump(resampled, fh, indent=2)

            counts = count_labels(resampled)
            for lbl, n in counts.items():
                agg[lbl] += n
            total = sum(counts.values())
            print(
                f"  {fname:<48s}  "
                + "  ".join(
                    f"{lbl}={counts[lbl]} ({100*counts[lbl]/total:.1f}%)"
                    for lbl in ["explicit", "latent", "creative"]
                )
            )

        per_folder_agg[split_name][folder_name] = dict(agg)

# ── summary ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 90)
print("OVERALL LABEL DISTRIBUTION PER FOLDER  (aggregated across all files in split)")
print("=" * 90)

for split_name in ["testing", "training"]:
    print(f"\n  {split_name.upper()}")
    print(f"  {'─' * 86}")
    for folder_name in FOLDER_NAMES:
        counts = per_folder_agg[split_name][folder_name]
        print(f"  {folder_name:15s}:  {fmt_row(counts)}")

print()
