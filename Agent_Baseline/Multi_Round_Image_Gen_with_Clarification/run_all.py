#!/usr/bin/env python3
"""Batch runner for clarification+multi-round — K={3,5,8} ablation."""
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
from agent import ClarificationMultiRoundAgent


def make_mock_client():
    class _Mock:
        text_model = "mock-text"
        image_model = "mock-image"
        _call = 0

        def chat(self, messages, model=None):
            self.__class__._call += 1
            if self.__class__._call % 3 == 0:
                return "1. Color palette? 2. Typography style?"
            return "Updated design prompt: A minimal banner, white background, product right, soft spring palette."

        def generate_image(self, prompt, model=None):
            import base64
            return base64.b64decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI6QAAAABJRU5ErkJggg=="
            )
    return _Mock()


def run_k(k, designers, assets_map, client, base_output_dir, resume=False):
    output_dir = Path(base_output_dir) / f"K{k}"
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / "results.json"
    prior = {}
    if resume and results_path.exists():
        with open(results_path) as f:
            for r in json.load(f):
                prior[r["case_idx"]] = r
        failed_ids = {i for i, r in prior.items() if not r.get("success")}
        print(f"  [K={k}] [resume] {len(failed_ids)} failed cases to retry.")
    else:
        failed_ids = None

    results = list(prior.values()) if resume else []

    for i, designer in enumerate(designers):
        if failed_ids is not None and i not in failed_ids:
            continue
        ua = DesignerUserAgent(client, designer, assets_map)
        print(f"  [K={k}] [{i+1:2d}/30] {ua.get_designer_summary()}")
        result = {
            "case_idx": i,
            "entry_idx": designer["entry_idx"],
            "designer_id": designer["designer_id"],
            "archetype": designer["archetype"],
        }
        try:
            agent = ClarificationMultiRoundAgent(client, max_rounds=k, output_dir=str(output_dir))
            png_path, meta = agent.run(ua, designer, i)
            result.update({"success": True, "png_path": str(png_path), "meta": meta})
        except Exception as e:
            result.update({"success": False, "error": str(e)})
            print(f"         ERR {e}", file=sys.stderr)
            traceback.print_exc()
        if resume:
            prior[i] = result
            results = list(prior.values())
        else:
            results.append(result)

    results_sorted = sorted(results, key=lambda x: x["case_idx"])
    (output_dir / "results.json").write_text(json.dumps(results_sorted, indent=2))
    total_ok = sum(1 for r in results_sorted if r.get("success"))
    print(f"  K={k}: {total_ok}/30  →  {output_dir}/results.json")
    return total_ok


def main():
    parser = argparse.ArgumentParser(description="Clarification+multi-round batch runner")
    parser.add_argument("--k", nargs="+", type=int, default=[3, 5, 8])
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Re-run only previously failed cases per K subdir")
    args = parser.parse_args()

    if args.dry_run:
        client = make_mock_client()
        print("[dry-run] Mock client active.")
    else:
        if not LLM_PROXY_API_KEY:
            print("ERROR: LLM_PROXY_API_KEY not set.")
            sys.exit(1)
        client = ProxyClient()

    designers = load_designers(max_entries=MAX_ENTRIES)
    assets_map = load_assets_mapping()

    t_start = time.time()
    for k in args.k:
        print(f"\n=== K={k} ===")
        run_k(k, designers, assets_map, client, args.output_dir, resume=args.resume)

    print(f"\nAll done in {round(time.time() - t_start, 1)}s")


if __name__ == "__main__":
    main()
