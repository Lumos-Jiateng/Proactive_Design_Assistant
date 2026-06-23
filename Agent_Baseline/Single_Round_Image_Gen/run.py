#!/usr/bin/env python3
"""Single-round image-generation baseline — CLI entrypoint."""
import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Generate a poster for one taxonomy query in a single LLM round."
    )
    parser.add_argument(
        "--taxonomy", default="../../Data_Creation/design_taxonomy.json",
        help="Path to design_taxonomy.json",
    )
    parser.add_argument("--index",      type=int, default=0,        help="Query index (0-based)")
    parser.add_argument("--output-dir", default="outputs",          help="Directory for outputs")
    parser.add_argument("--dry-run",    action="store_true",        help="Use mock client (no network)")
    parser.add_argument("--text-model",  default=None,              help="Override text model")
    parser.add_argument("--image-model", default=None,              help="Override image model")
    args = parser.parse_args()

    # ------------------------------------------------------------------ query
    from taxonomy import get_query
    query = get_query(args.taxonomy, args.index)
    print(f"\n[Query {args.index}]  {query['category']} / {query['type']}")
    print(f"  Spec: {query['spec']}")

    # ------------------------------------------------------------------ client
    if args.dry_run:
        from mock_client import MockClient
        client = MockClient()
        print("\n[dry-run] Mock client active — no network calls.\n")
    else:
        from config import LLM_PROXY_API_KEY, TEXT_MODEL, IMAGE_MODEL
        if not LLM_PROXY_API_KEY:
            print("ERROR: LLM_PROXY_API_KEY not set. Copy .env.example → .env and fill it in.")
            sys.exit(1)
        from llm_client import ProxyClient
        client = ProxyClient(
            text_model=args.text_model   or TEXT_MODEL,
            image_model=args.image_model or IMAGE_MODEL,
        )

    # ------------------------------------------------------------------ run
    from agent import SingleRoundImageAgent
    agent = SingleRoundImageAgent(client, output_dir=args.output_dir)

    print("Expanding brief with text model...")
    png_path, meta = agent.run(query, args.index)

    print(f"\n--- Expanded prompt ---\n{meta['expanded_prompt']}\n")
    print(f"Image : {png_path.resolve()}")
    print(f"Meta  : {(png_path.with_suffix('.meta.json')).resolve()}")
    t = meta["timing"]
    print(f"Timing: expand={t['expand_s']}s  render={t['render_s']}s  total={t['total_s']}s")


if __name__ == "__main__":
    main()
