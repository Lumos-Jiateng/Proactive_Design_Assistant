#!/usr/bin/env python3
"""Batch runner for the proactive design agent — 30 designer cases."""
import argparse
import json
import sys
import traceback
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.config import LLM_PROXY_API_KEY, MAX_ENTRIES
from shared.llm_client import ProxyClient
from shared.data_loader import load_designers, load_assets_mapping
from User_Modeling.User_agent.user_agent import DesignerUserAgent
from agent import ProactiveDesignAgent


def make_mock_client():
    class _Mock:
        text_model = "mock-text"
        image_model = "mock-image"
        _n = 0

        def chat(self, messages, model=None):
            self.__class__._n += 1
            n = self.__class__._n % 3
            if n == 1:
                return (
                    "DESIGN SPACE:\n"
                    "- color: specified: soft spring tones | unspecified: exact palette\n"
                    "- typography: specified: grotesk sans | unspecified: weight/size\n"
                    "CLARIFICATION NEEDED:\n"
                    "- color: palette choice drives seasonal feel\n"
                    "- layout: split vs centered affects hierarchy"
                )
            elif n == 2:
                return "1. Color palette direction? 2. Typography weight? 3. Left/right split or centered?"
            return "A refined minimal banner: asymmetric split, soft botanical greens and mineral white, precise grotesk headline, products on right, generous negative space, spring morning light."

        def generate_image(self, prompt, model=None):
            import base64
            return base64.b64decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI6QAAAABJRU5ErkJggg=="
            )
    return _Mock()


def main():
    parser = argparse.ArgumentParser(description="Proactive design agent batch runner")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Re-run only previously failed cases")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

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
    agent = ProactiveDesignAgent(client, output_dir=str(output_dir))

    results_path = output_dir / "results.json"
    prior = {}
    if args.resume and results_path.exists():
        with open(results_path) as f:
            for r in json.load(f):
                prior[r["case_idx"]] = r
        failed_ids = {i for i, r in prior.items() if not r.get("success")}
        print(f"[resume] {len(failed_ids)} failed cases to retry.")
    else:
        failed_ids = None

    results = list(prior.values()) if args.resume else []
    t_start = time.time()

    for i, designer in enumerate(designers):
        if failed_ids is not None and i not in failed_ids:
            continue
        ua = DesignerUserAgent(client, designer, assets_map)
        print(f"[{i+1:2d}/30] {ua.get_designer_summary()}")
        result = {
            "case_idx": i,
            "entry_idx": designer["entry_idx"],
            "designer_id": designer["designer_id"],
            "archetype": designer["archetype"],
        }
        try:
            png_path, meta = agent.run(ua, designer, i)
            result.update({"success": True, "png_path": str(png_path), "meta": meta})
            print(f"         OK  {png_path}")
        except Exception as e:
            result.update({"success": False, "error": str(e)})
            print(f"         ERR {e}", file=sys.stderr)
            traceback.print_exc()
        if args.resume:
            prior[i] = result
            results = list(prior.values())
        else:
            results.append(result)

    results_sorted = sorted(results, key=lambda x: x["case_idx"])
    (output_dir / "results.json").write_text(json.dumps(results_sorted, indent=2))
    total_ok = sum(1 for r in results_sorted if r.get("success"))
    print(f"\nDone: {total_ok}/30 succeeded in {round(time.time() - t_start, 1)}s")


if __name__ == "__main__":
    main()
