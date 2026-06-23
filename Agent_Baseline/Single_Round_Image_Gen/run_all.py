#!/usr/bin/env python3
"""Batch runner: single-round generation for all 30 designer cases."""
import argparse
import json
import sys
import traceback
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.config import LLM_PROXY_API_KEY, MAX_ENTRIES
from shared.llm_client import ProxyClient
from shared.data_loader import load_designers, load_assets_mapping
from User_Modeling.User_agent.user_agent import DesignerUserAgent
from designer_agent import SingleRoundDesignerAgent


def make_mock_client():
    class _Mock:
        text_model = "mock-text"
        image_model = "mock-image"

        def chat(self, messages, model=None):
            return "A clean, minimal web banner: white background, product composition on the right, bold headline on the left, soft spring palette with muted greens and blush."

        def generate_image(self, prompt, model=None):
            import base64
            # 1×1 white PNG
            return base64.b64decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI6QAAAABJRU5ErkJggg=="
            )
    return _Mock()


def main():
    parser = argparse.ArgumentParser(description="Single-round designer batch runner")
    parser.add_argument("--output-dir", default="outputs_designer")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Re-run only previously failed cases (reads results.json)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        client = make_mock_client()
        print("[dry-run] Mock client active — no network calls.")
    else:
        if not LLM_PROXY_API_KEY:
            print("ERROR: LLM_PROXY_API_KEY not set. Copy .env.example → .env and fill it in.")
            sys.exit(1)
        client = ProxyClient()

    designers = load_designers(max_entries=MAX_ENTRIES)
    assets_map = load_assets_mapping()
    agent = SingleRoundDesignerAgent(client, output_dir=str(output_dir))

    # Load prior results if resuming
    results_path = output_dir / "results.json"
    prior = {}
    if args.resume and results_path.exists():
        with open(results_path) as f:
            for r in json.load(f):
                prior[r["case_idx"]] = r
        failed_ids = {i for i, r in prior.items() if not r.get("success")}
        print(f"[resume] {len(failed_ids)} failed cases to retry out of {len(prior)} prior results.")
    else:
        failed_ids = None

    results = list(prior.values()) if args.resume else []
    successes = sum(1 for r in results if r.get("success"))
    t_total = time.time()

    for i, designer in enumerate(designers):
        if failed_ids is not None and i not in failed_ids:
            continue  # skip already-passed cases
        ua = DesignerUserAgent(client, designer, assets_map)
        summary = ua.get_designer_summary()
        print(f"[{i+1:2d}/30] {summary}")
        result = {
            "case_idx": i,
            "entry_idx": designer["entry_idx"],
            "designer_id": designer["designer_id"],
            "archetype": designer["archetype"],
        }
        try:
            png_path, meta = agent.run(ua, designer, i)
            result.update({"success": True, "png_path": str(png_path), "meta": meta})
            successes += 1
            print(f"         OK  {png_path}")
        except Exception as e:
            result.update({"success": False, "error": str(e)})
            print(f"         ERR {e}", file=sys.stderr)
            traceback.print_exc()
        # Update results list in-place
        if args.resume:
            prior[i] = result
            results = list(prior.values())
        else:
            results.append(result)

    results_sorted = sorted(results, key=lambda x: x["case_idx"])
    (output_dir / "results.json").write_text(json.dumps(results_sorted, indent=2))
    elapsed = round(time.time() - t_total, 1)
    total_ok = sum(1 for r in results if r.get("success"))
    print(f"\nDone: {total_ok}/30 succeeded in {elapsed}s  →  {output_dir}/results.json")


if __name__ == "__main__":
    main()
