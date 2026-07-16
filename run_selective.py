#!/usr/bin/env python3
"""
Selective pipeline runner.

Re-run specific pipelines for specific cases/levels without modifying run_testing_eval.py.
Monkey-patches its module globals to limit execution to the requested pipelines.

After evaluation, new results are MERGED into all_pipelines_summary.json so that
existing results for other pipelines are preserved.

Usage:
  # Run the three changed pipelines for case_000 at 10% — force re-run:
  python run_selective.py --force

  # Specify pipelines/levels/case explicitly:
  python run_selective.py \\
      --pipelines agent_ours_multi multi_round_caption clarification_multi \\
      --pct 10 --case 0 --force

  # Re-run eval only (generation already done):
  python run_selective.py --eval-only --force

  # Dry-run check:
  python run_selective.py --dry-run

Pipelines available:
  no_interaction,
  text_only_caption, text_only_clarification, text_only_crystallization,
  image_only,
  text_and_image_clarification, text_and_image_crystallization
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "User_Modeling" / "User_agent"))

# ── import run_testing_eval WITHOUT running main() ───────────────────────────
import run_testing_eval as _rte

from shared.config import LLM_PROXY_API_KEY
from shared.llm_client import ProxyClient
from shared.data_loader import load_testing_entry, load_assets_mapping

TESTING_DIR  = ROOT / "User_Modeling" / "resampling" / "testing"
RESULTS_ROOT = ROOT / "Results"
BRIEF_DIR    = ROOT / "User_Modeling" / "User_agent" / "briefings"
TARGET_JSON  = "banners_advertisements_solutions.json"
ENTRY_IDX    = 0

# Snapshot the original module constants (before any patching)
_ALL_PIPELINES     = list(_rte.PIPELINES)
_ALL_K_CHECKPOINTS = dict(_rte.MULTI_ROUND_K_CHECKPOINTS)

# Default pipelines for this selective runner
_DEFAULT_PIPELINES = ["text_and_image_crystallization", "text_only_caption", "text_and_image_clarification"]


# ── helpers ───────────────────────────────────────────────────────────────────

def _wipe_case(results_dir: Path, pipe_key: str, case_idx: int):
    """Delete the case_NNN directory for a pipeline to force re-run."""
    case_dir = results_dir / pipe_key / f"case_{case_idx:03d}"
    if case_dir.exists():
        shutil.rmtree(case_dir)
        print(f"  [force] wiped {case_dir.relative_to(ROOT)}")


def _wipe_eval_cache(results_dir: Path, pipe_key: str, case_idx: int):
    """Delete per-case eval JSON files so evaluation is forced to re-run."""
    case_name = f"case_{case_idx:03d}"
    if pipe_key in _ALL_K_CHECKPOINTS:
        for k in _ALL_K_CHECKPOINTS[pipe_key]:
            p = results_dir / "eval" / f"{pipe_key}/K{k}" / f"{case_name}_eval.json"
            if p.exists():
                p.unlink()
                print(f"  [force] wiped {p.relative_to(ROOT)}")
    else:
        p = results_dir / "eval" / pipe_key / f"{case_name}_eval.json"
        if p.exists():
            p.unlink()
            print(f"  [force] wiped {p.relative_to(ROOT)}")


def _merge_eval_summary(results_dir: Path, new_summaries: dict) -> dict:
    """
    Merge new_summaries into the existing all_pipelines_summary.json.
    New results for a key override the old; keys not in new_summaries are kept.
    """
    summary_path = results_dir / "eval" / "all_pipelines_summary.json"
    existing: dict = {}
    if summary_path.exists():
        try:
            existing = json.loads(summary_path.read_text())
        except Exception:
            pass
    merged = {**existing, **new_summaries}
    summary_path.write_text(json.dumps(merged, indent=2))
    return merged


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Selective pipeline runner — re-run specific pipelines without "
                    "touching run_testing_eval.py."
    )
    parser.add_argument(
        "--pipelines", nargs="+", default=_DEFAULT_PIPELINES,
        help=f"Pipelines to run (default: {_DEFAULT_PIPELINES}). "
             f"Available: {_ALL_PIPELINES}",
    )
    parser.add_argument(
        "--pct", nargs="*", type=int, default=[10],
        help="Explicit%% levels to run (default: 10)",
    )
    parser.add_argument(
        "--case", type=int, default=0,
        help="Designer case index (default: 0)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Wipe existing case dirs and eval cache before re-running",
    )
    parser.add_argument(
        "--eval-only", action="store_true",
        help="Skip generation; re-run evaluation only (use with --force to clear eval cache)",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    # Validate pipeline names
    for p in args.pipelines:
        if p not in _ALL_PIPELINES:
            print(f"ERROR: unknown pipeline '{p}'. Available: {_ALL_PIPELINES}")
            sys.exit(1)

    # Set up log file — include case index + PID to avoid collisions when
    # multiple sessions are launched simultaneously
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"selective_case{args.case:03d}_{ts}.log"

    # Tee stdout to log file
    import io, os

    class _Tee:
        def __init__(self, *streams):
            self._streams = streams
        def write(self, data):
            for s in self._streams:
                s.write(data)
                s.flush()
        def flush(self):
            for s in self._streams:
                s.flush()
        # Forward other attributes to the first stream
        def __getattr__(self, name):
            return getattr(self._streams[0], name)

    log_file = open(log_path, "w", buffering=1)
    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)

    print(f"[selective] log → {log_path}")
    print(f"[selective] pipelines  = {args.pipelines}")
    print(f"[selective] pct levels = {args.pct}")
    print(f"[selective] case       = {args.case}")
    print(f"[selective] force      = {args.force}")
    print(f"[selective] eval_only  = {args.eval_only}")
    print()

    # ── monkey-patch the module globals so run_generation/run_evaluation
    #    only touch our chosen pipelines
    _rte.PIPELINES = list(args.pipelines)
    _rte.MULTI_ROUND_K_CHECKPOINTS = {
        k: v for k, v in _ALL_K_CHECKPOINTS.items() if k in args.pipelines
    }

    # ── client ────────────────────────────────────────────────────────────────
    if args.dry_run:
        client = _rte._mock_client()
        print("[dry-run] mock client active\n")
    else:
        if not LLM_PROXY_API_KEY:
            print("ERROR: LLM_PROXY_API_KEY not set")
            sys.exit(1)
        client = ProxyClient()

    assets_map = load_assets_mapping()
    BRIEF_DIR.mkdir(parents=True, exist_ok=True)
    t_global = time.time()
    case_idx = args.case

    for pct in args.pct:
        dir_name  = f"{pct}_explicit"
        json_path = TESTING_DIR / dir_name / TARGET_JSON
        if not json_path.exists():
            print(f"[SKIP] {json_path} not found\n")
            continue

        print(f"{'='*64}")
        print(f"  Explicit {pct}%  ({dir_name})")
        print(f"{'='*64}")

        designers   = load_testing_entry(str(json_path), entry_idx=ENTRY_IDX)
        results_dir = RESULTS_ROOT / dir_name
        results_dir.mkdir(parents=True, exist_ok=True)

        designer = designers[case_idx]
        print(f"  Target: case_{case_idx:03d}  "
              f"designer_id={designer['designer_id']}  archetype={designer['archetype']}\n")

        # Force wipe
        if args.force:
            print("  Wiping existing outputs and eval cache…")
            for pipe_key in args.pipelines:
                if not args.eval_only:
                    _wipe_case(results_dir, pipe_key, case_idx)
                _wipe_eval_cache(results_dir, pipe_key, case_idx)
            print()

        # Pre-generate/load shared briefing
        from user_agent import DesignerUserAgent
        ua_brief = DesignerUserAgent(
            client=client, designer_data=designer,
            assets_map=assets_map, brief_cache_dir=BRIEF_DIR,
        )
        print(f"  Loading briefing for designer {designer['designer_id']}…")
        try:
            briefing = ua_brief.get_briefing()
            print(f"  brief_id={briefing['brief_id']}  "
                  f"assets={len(briefing.get('asset_paths', []))}\n")
        except Exception as e:
            print(f"  Briefing failed: {e} — will retry inside each pipeline\n")

        # Generation
        if not args.eval_only:
            _rte.run_generation(
                designers, assets_map, client, results_dir, BRIEF_DIR,
                args.pipelines, case_idx, dry_run=args.dry_run,
            )

        # Evaluation — merge results rather than overwriting
        print(f"\n  Running evaluation for {pct}% level…")
        new_summaries = _rte.run_evaluation(
            designers, assets_map, client, results_dir, case_idx,
        )
        merged = _merge_eval_summary(results_dir, new_summaries)

        # Summary table
        print(f"\n  Summary — {pct}% explicit (selective):")
        print(f"  {'pipeline':<35}  {'w_score':>8}  {'exp%':>6}  {'lat%':>6}  "
              f"{'cre%':>6}  {'cov%':>6}  {'gen':>6}  {'tok/disc':>9}")
        print(f"  {'-'*87}")
        for pk in sorted(new_summaries):
            s   = new_summaries[pk]
            vl  = s.get("vlm_scores", {})
            cv  = s.get("coverage", {})
            ef  = s.get("efficiency", {})
            w   = vl.get("w_score", "-")
            ex  = vl.get("explicit_sat_pct", "-")
            la  = vl.get("latent_sat_pct", "-")
            cr  = vl.get("creative_sat_pct", "-")
            cov = cv.get("total_coverage_pct", "-")
            gen = ef.get("total_generated", "-")
            tpd = ef.get("tokens_per_discovery", None)
            tpd_str = str(tpd) if tpd is not None else "inf"
            print(f"  {pk:<35}  {str(w):>8}  {str(ex):>6}  {str(la):>6}  "
                  f"{str(cr):>6}  {str(cov):>6}  {str(gen):>6}  {tpd_str:>9}")
        print()

    print(f"All done in {round(time.time() - t_global, 1)}s")
    print(f"Results → {RESULTS_ROOT}/")
    print(f"Log     → {log_path}")
    log_file.close()


if __name__ == "__main__":
    main()
