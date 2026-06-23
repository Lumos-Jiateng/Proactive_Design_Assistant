#!/usr/bin/env python3
"""
Design space augmentation pipeline — CLI entrypoint.

Usage examples:
  # First entry in the taxonomy (default)
  python run.py

  # Specific category / type
  python run.py --category "Posters" --type "Event Poster"

  # All entries in the taxonomy
  python run.py --all

  # Fewer augmentation rounds (faster for testing)
  python run.py --augment-rounds 2
"""
import argparse
import json
import sys
from pathlib import Path


def _load_taxonomy_entries(taxonomy_path: str) -> list[tuple[str, str]]:
    """Return a flat list of (category, type) from design_taxonomy.json."""
    raw = json.loads(Path(taxonomy_path).read_text())
    if isinstance(raw, dict) and "taxonomy" in raw:
        raw = raw["taxonomy"]
    entries = []
    for cat in raw:
        category = cat.get("category", "")
        for t in cat.get("types", []):
            entries.append((category, t.get("type", "")))
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Enumerate and augment design spaces via multi-round LLM pipeline."
    )
    parser.add_argument(
        "--taxonomy", default="../design_taxonomy.json",
        help="Path to design_taxonomy.json",
    )
    parser.add_argument("--category",        default=None,  help="Design category")
    parser.add_argument("--type",            default=None,  help="Design type")
    parser.add_argument("--augment-rounds",  type=int, default=5,
                        help="Number of augmentation rounds (default 5)")
    parser.add_argument("--output-dir",      default="outputs")
    parser.add_argument("--all",             action="store_true",
                        help="Run for ALL category/type combinations in the taxonomy")
    args = parser.parse_args()

    # ------------------------------------------------------------------ client
    from config import LLM_PROXY_API_KEY
    if not LLM_PROXY_API_KEY:
        print("ERROR: LLM_PROXY_API_KEY not set. "
              "Add it to .env or ../../Agent_Baseline/Single_Round_Image_Gen/.env")
        sys.exit(1)
    from llm_client import TextClient
    client = TextClient()

    # ------------------------------------------------------------------ targets
    all_entries = _load_taxonomy_entries(args.taxonomy)
    if not all_entries:
        print(f"ERROR: No entries found in {args.taxonomy}")
        sys.exit(1)

    if args.all:
        targets = all_entries
    elif args.category and args.type:
        targets = [(args.category, args.type)]
    elif args.category:
        targets = [(c, t) for c, t in all_entries if c == args.category][:1]
    else:
        targets = [all_entries[0]]

    print(f"Targets: {len(targets)} category/type pair(s), "
          f"{args.augment_rounds} augmentation round(s) each.")

    # ------------------------------------------------------------------ run
    from pipeline import run_pipeline
    for category, type_name in targets:
        run_pipeline(
            client, category, type_name,
            n_augment_rounds=args.augment_rounds,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
