#!/usr/bin/env python3
"""
Testing pipeline runner — one case per explicit% level, all 7 pipelines.

For each explicit% level (10, 30, 50, 70), loads entry_idx=0 of
banners_advertisements_solutions.json and runs case_001 through every
pipeline variant. Each pipeline call retries indefinitely on any error.

Results layout:
  Results/{pct}_explicit/
    briefings/             — shared briefing cache (one per designer×level)
    single_round/          — case_001/ + results.json
    clarification/
    multi_round/K3/  K5/
    clarification_multi/K3/  K5/
    agent_ours/
    eval/                  — evaluation outputs

Usage:
  python run_testing_eval.py
  python run_testing_eval.py --pct 10 30      # specific levels
  python run_testing_eval.py --eval-only      # skip generation, re-run eval
  python run_testing_eval.py --dry-run        # mock client, no API calls
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "User_Modeling" / "User_agent"))

from shared.config import LLM_PROXY_API_KEY, EVAL_MODEL
from shared.llm_client import ProxyClient
from shared.data_loader import load_testing_entry, load_assets_mapping

TESTING_DIR  = ROOT / "User_Modeling" / "resampling" / "testing"
RESULTS_ROOT = ROOT / "Results"
BRIEF_DIR    = ROOT / "User_Modeling" / "User_agent" / "briefings"
TARGET_JSON  = "banners_advertisements_solutions.json"
ENTRY_IDX    = 0
ONLY_CASE    = 3          # run case_003 only (designer index 3)
PCT_LEVELS   = [10, 30, 50, 70]

# Pipelines to run
PIPELINES = [
    "single_round",
    "clarification",
    "multi_round/K3",
    "multi_round/K5",
    "clarification_multi/K3",
    "clarification_multi/K5",
    "agent_ours",
    "agent_ours_multi/K1",
    "agent_ours_multi/K3",
]

# Retry parameters
_RETRY_INIT_WAIT  = 20    # seconds before first retry
_RETRY_MAX_WAIT   = 300   # cap at 5 min between retries


# ── dynamic imports ───────────────────────────────────────────────────────────

def _load(rel_path):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location("_mod", path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_agent(pipe_key, client, out_dir):
    out_dir = Path(out_dir)
    if pipe_key == "single_round":
        return _load("Agent_Baseline/Single_Round_Image_Gen/designer_agent.py") \
                   .SingleRoundDesignerAgent(client, output_dir=str(out_dir))
    if pipe_key == "clarification":
        return _load("Agent_Baseline/Single_Round_with_Clarification/agent.py") \
                   .ClarificationAgent(client, output_dir=str(out_dir))
    if pipe_key.startswith("multi_round/K"):
        k = int(pipe_key.split("K")[1])
        return _load("Agent_Baseline/Multiple_Round_Image_Gen/agent.py") \
                   .MultiRoundDesignerAgent(client, max_rounds=k, output_dir=str(out_dir))
    if pipe_key.startswith("clarification_multi/K"):
        k = int(pipe_key.split("K")[1])
        return _load("Agent_Baseline/Multi_Round_Image_Gen_with_Clarification/agent.py") \
                   .ClarificationMultiRoundAgent(client, max_rounds=k, output_dir=str(out_dir))
    if pipe_key == "agent_ours":
        return _load("Agent_Ours/agent.py") \
                   .ProactiveDesignAgent(client, output_dir=str(out_dir))
    if pipe_key.startswith("agent_ours_multi/K"):
        k = int(pipe_key.split("K")[1])
        return _load("Agent_Ours/agent_multi.py") \
                   .AgentOursMulti(client, max_rounds=k, output_dir=str(out_dir))
    raise ValueError(f"Unknown pipeline: {pipe_key}")


def _UA():
    from user_agent import DesignerUserAgent
    return DesignerUserAgent


# ── mock client ───────────────────────────────────────────────────────────────

def _mock_client():
    class _Mock:
        text_model = "mock-text"
        image_model = "mock-image"

        def chat(self, messages, model=None):
            return (
                "INTENT SCORES:\n"
                "- brand identity: 4/5 — clearly shown\n"
                "ASSETS USED: partial — some assets visible\n"
                "SATISFIED COUNT: 1 / 1\n"
                "FULLY SATISFIED COUNT: 0 / 1\n"
                "OVERALL ASSESSMENT: Decent design with room for improvement."
            )

        def generate_image(self, prompt, model=None):
            import base64
            return base64.b64decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwADhQGAWjR9awAAAABJRU5ErkJggg=="
            )
    return _Mock()


# ── retry-forever pipeline runner ─────────────────────────────────────────────

def run_with_retry(pipe_key, client, out_dir, designer, case_idx,
                   assets_map, brief_dir, dry_run=False):
    """
    Run one pipeline case for one designer, retrying indefinitely on any error.
    Creates a fresh agent + user agent for every attempt.
    Wipes the case_dir before each retry to avoid stale partial outputs.
    """
    UA = _UA()
    wait = _RETRY_INIT_WAIT
    attempt = 0

    while True:
        attempt += 1
        case_dir = Path(out_dir) / f"case_{case_idx:03d}"

        # Wipe partial outputs from prior failed attempt
        if attempt > 1 and case_dir.exists():
            shutil.rmtree(case_dir)

        agent = _make_agent(pipe_key, client, out_dir)
        ua    = UA(client=client, designer_data=designer, assets_map=assets_map,
                   brief_cache_dir=brief_dir)
        try:
            img_path, meta = agent.run(ua, designer, case_idx)
            case_dir_path = Path(out_dir) / f"case_{case_idx:03d}"

            # Save rule-based exploration metric
            released = ua.get_released_dims()
            (case_dir_path / "released_dims.json").write_text(json.dumps(released, indent=2))

            # Save intent revisions (may be empty list)
            revisions = ua.get_revisions()
            (case_dir_path / "revisions.json").write_text(json.dumps(revisions, indent=2))

            # Save token burden metric
            burden = ua.get_token_burden()
            (case_dir_path / "token_burden.json").write_text(json.dumps(burden, indent=2))

            # Save revised intent profile if any revisions occurred
            if revisions:
                revised_intents = ua.get_all_intents()
                (case_dir_path / "revised_intents.json").write_text(
                    json.dumps(revised_intents, indent=2)
                )

            return img_path, meta
        except Exception as e:
            err_msg = f"{type(e).__name__}: {e}"
            if dry_run:
                raise RuntimeError(err_msg)
            actual_wait = min(wait, _RETRY_MAX_WAIT)
            print(f"    [{pipe_key}] attempt {attempt} failed: {err_msg}")
            print(f"               retrying in {actual_wait}s…")
            time.sleep(actual_wait)
            wait = min(wait * 2, _RETRY_MAX_WAIT)


# ── generation phase ──────────────────────────────────────────────────────────

def run_generation(designers, assets_map, client, results_dir, brief_dir,
                   pipelines, case_idx, dry_run=False):
    designer = designers[case_idx]
    gen_summary = {}

    for pipe_key in pipelines:
        out_dir  = results_dir / pipe_key
        out_dir.mkdir(parents=True, exist_ok=True)
        done_img = out_dir / f"case_{case_idx:03d}" / "final_image.png"

        # Skip if already completed
        if done_img.exists():
            print(f"  [{pipe_key}]  SKIP (already done)")
            rec = {
                "case_idx":    case_idx,
                "entry_idx":   designer["entry_idx"],
                "designer_id": designer["designer_id"],
                "archetype":   designer["archetype"],
                "success":     True,
                "elapsed_s":   0,
                "png_path":    str(done_img),
                "skipped":     True,
            }
            gen_summary[pipe_key] = rec
            continue

        print(f"  [{pipe_key}]  case {case_idx:03d}  "
              f"designer={designer['designer_id']}  archetype={designer['archetype']}")
        t0 = time.time()
        try:
            img_path, meta = run_with_retry(
                pipe_key, client, out_dir, designer, case_idx,
                assets_map, brief_dir, dry_run=dry_run,
            )
            elapsed = round(time.time() - t0, 1)
            rec = {
                "case_idx": case_idx,
                "entry_idx":   designer["entry_idx"],
                "designer_id": designer["designer_id"],
                "archetype":   designer["archetype"],
                "success":     True,
                "elapsed_s":   elapsed,
                "png_path":    str(img_path),
            }
            print(f"         OK  ({elapsed}s)  {img_path.name}")
        except Exception as e:
            elapsed = round(time.time() - t0, 1)
            rec = {
                "case_idx":    case_idx,
                "entry_idx":   designer["entry_idx"],
                "designer_id": designer["designer_id"],
                "archetype":   designer["archetype"],
                "success":     False,
                "elapsed_s":   elapsed,
                "error":       str(e),
            }
            print(f"         ERR ({elapsed}s)  {e}")

        (out_dir / "results.json").write_text(json.dumps([rec], indent=2))
        gen_summary[pipe_key] = rec
        print()

    return gen_summary


# ── evaluation phase ──────────────────────────────────────────────────────────

def run_evaluation(designers, assets_map, client, results_dir, case_idx):
    sys.path.insert(0, str(ROOT / "Agent_Auto_Evaluation"))
    from evaluator import DesignEvaluator
    from run_eval import compute_summary

    UA = _UA()
    evaluator = DesignEvaluator(client, eval_model=EVAL_MODEL)
    designer  = designers[case_idx]

    # Lazy-create eval user-agent for base intents and asset refs (no LLM needed)
    ua_base    = UA(client=None, designer_data=designer, assets_map=assets_map)
    base_intents = ua_base.get_all_intents_text()
    asset_refs   = ua_base.get_asset_refs_for_eval()

    all_summaries = {}
    case_dir_name = f"case_{case_idx:03d}"

    # Walk all pipeline output dirs that contain our case dir
    pipe_out_dirs = [
        results_dir / p for p in PIPELINES
        if (results_dir / p / case_dir_name / "final_image.png").exists()
    ]

    for pipe_out in pipe_out_dirs:
        pipe_key  = pipe_out.relative_to(results_dir).as_posix()
        eval_out  = results_dir / "eval" / pipe_key
        eval_out.mkdir(parents=True, exist_ok=True)
        img       = pipe_out / case_dir_name / "final_image.png"
        eval_file = eval_out / f"{case_dir_name}_eval.json"

        # Load released dims for exploration + model-based metrics
        released_file = pipe_out / case_dir_name / "released_dims.json"
        released_data = {}
        if released_file.exists():
            try:
                released_data = json.loads(released_file.read_text())
            except Exception:
                pass

        # Load intent revisions (if any happened during this pipeline's run)
        revisions_file = pipe_out / case_dir_name / "revisions.json"
        revisions_data = []
        if revisions_file.exists():
            try:
                revisions_data = json.loads(revisions_file.read_text())
            except Exception:
                pass

        # Load token burden
        burden_file = pipe_out / case_dir_name / "token_burden.json"
        burden_data = None
        if burden_file.exists():
            try:
                burden_data = json.loads(burden_file.read_text())
            except Exception:
                pass

        # Use revised intent profile if revisions occurred
        revised_path = pipe_out / case_dir_name / "revised_intents.json"
        if revised_path.exists():
            try:
                revised = json.loads(revised_path.read_text())
                intents = "\n".join(
                    f"[{i['label']}/{i['layer']}] {i['dimension']}: {i['choice']}"
                    for i in revised
                )
                print(f"  [eval] {pipe_key} (using revised intents, "
                      f"{len(revisions_data)} revision(s))")
            except Exception:
                intents = base_intents
        else:
            intents = base_intents

        # Skip if eval already completed successfully
        if eval_file.exists():
            try:
                cached  = json.loads(eval_file.read_text())
                summary = compute_summary([cached], coverage_data=released_data,
                                          burden_data=burden_data,
                                          revisions_data=revisions_data)
                (eval_out / "eval_summary.json").write_text(json.dumps(summary, indent=2))
                all_summaries[pipe_key] = summary
                w  = summary.get("vlm_scores", {}).get("w_score", "?")
                ex = summary.get("vlm_scores", {}).get("explicit_sat_pct", "?")
                la = summary.get("vlm_scores", {}).get("latent_sat_pct", "?")
                cr = summary.get("vlm_scores", {}).get("creative_sat_pct", "?")
                cov= summary.get("coverage",   {}).get("total_coverage_pct", "?")
                burden_tot = burden_data.get("total_burden", "?") if burden_data else "?"
                print(f"  [eval] {pipe_key}")
                print(f"         w_score={w}  exp={ex}%  lat={la}%  cre={cr}%  "
                      f"coverage={cov}%  burden={burden_tot}tok")
                continue
            except Exception:
                pass  # corrupt cache — re-evaluate

        print(f"  [eval] {pipe_key}")
        try:
            result = evaluator.evaluate(img, intents, designer, asset_refs=asset_refs)
            result["case_idx"] = case_idx
            result["pipeline"] = pipe_key

            # ── Model-based judge: of released dims, how many satisfied? ─────
            released_names = set(released_data.get("released_dim_names", []))
            if released_names:
                rel_scores = [
                    s for s in result.get("intent_scores", [])
                    if s["dimension"] in released_names
                ]
                rel_sat = sum(1 for s in rel_scores if s["score"] >= 4)
                result["released_satisfied"]       = rel_sat
                result["released_total"]           = len(released_names)
                result["released_satisfied_ratio"] = (
                    round(rel_sat / len(released_names), 3) if released_names else 0
                )

            eval_file.write_text(json.dumps(result, indent=2))
            summary = compute_summary([result], coverage_data=released_data,
                                      burden_data=burden_data,
                                      revisions_data=revisions_data)
            (eval_out / "eval_summary.json").write_text(json.dumps(summary, indent=2))
            all_summaries[pipe_key] = summary

            w   = summary.get("vlm_scores", {}).get("w_score", "?")
            ex  = summary.get("vlm_scores", {}).get("explicit_sat_pct", "?")
            la  = summary.get("vlm_scores", {}).get("latent_sat_pct", "?")
            cr  = summary.get("vlm_scores", {}).get("creative_sat_pct", "?")
            cov = summary.get("coverage",   {}).get("total_coverage_pct", "?")
            burden_tot = burden_data.get("total_burden", "?") if burden_data else "?"
            print(f"         w_score={w}  exp={ex}%  lat={la}%  cre={cr}%  "
                  f"coverage={cov}%  burden={burden_tot}tok")
        except Exception as e:
            print(f"         ERR: {e}", file=sys.stderr)
            traceback.print_exc()

    (results_dir / "eval" / "all_pipelines_summary.json").write_text(
        json.dumps(all_summaries, indent=2)
    )
    return all_summaries


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pct", nargs="*", type=int, default=None,
                        help="Explicit%% levels (default: 10 30 50 70)")
    parser.add_argument("--case", type=int, default=ONLY_CASE,
                        help=f"Designer case index to run (default: {ONLY_CASE})")
    parser.add_argument("--eval-only", action="store_true",
                        help="Skip generation; re-run evaluation only")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    pct_levels = args.pct if args.pct else PCT_LEVELS
    case_idx_override = args.case

    if args.dry_run:
        client = _mock_client()
        print("[dry-run] mock client active\n")
    else:
        if not LLM_PROXY_API_KEY:
            print("ERROR: LLM_PROXY_API_KEY not set")
            sys.exit(1)
        client = ProxyClient()

    assets_map = load_assets_mapping()
    BRIEF_DIR.mkdir(parents=True, exist_ok=True)
    t_global = time.time()

    print(f"Running case_{case_idx_override:03d} across {len(pct_levels)} explicit levels, "
          f"{len(PIPELINES)} pipelines\n")

    for pct in pct_levels:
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

        designer = designers[case_idx_override]
        print(f"  Target: case_{case_idx_override:03d}  "
              f"designer_id={designer['designer_id']}  archetype={designer['archetype']}\n")

        # Pre-generate/load shared briefing
        UA = _UA()
        ua_brief = UA(client=client, designer_data=designer,
                      assets_map=assets_map, brief_cache_dir=BRIEF_DIR)
        print(f"  Loading briefing for designer {designer['designer_id']}…")
        try:
            briefing = ua_brief.get_briefing()
            print(f"  brief_id={briefing['brief_id']}  "
                  f"assets={len(briefing.get('asset_paths', []))}\n")
        except Exception as e:
            print(f"  Briefing failed: {e} — will retry inside each pipeline\n")

        if not args.eval_only:
            run_generation(designers, assets_map, client, results_dir, BRIEF_DIR,
                           PIPELINES, case_idx_override, dry_run=args.dry_run)

        print(f"  Running evaluation for {pct}% level…")
        summaries = run_evaluation(designers, assets_map, client, results_dir,
                                   case_idx_override)

        print(f"\n  Summary — {pct}% explicit:")
        print(f"  {'pipeline':<35}  {'w_score':>8}  {'exp%':>6}  {'lat%':>6}  "
              f"{'cre%':>6}  {'burden':>8}")
        print(f"  {'-'*75}")
        for pk in PIPELINES:
            s   = summaries.get(pk, {})
            vl  = s.get("vlm_scores", {})
            bd  = s.get("token_burden", {})
            w   = vl.get("w_score", "-")
            ex  = vl.get("explicit_sat_pct", "-")
            la  = vl.get("latent_sat_pct", "-")
            cr  = vl.get("creative_sat_pct", "-")
            bur = bd.get("total_burden", "-")
            print(f"  {pk:<35}  {str(w):>8}  {str(ex):>6}  {str(la):>6}  "
                  f"{str(cr):>6}  {str(bur):>8}")
        print()

    print(f"All done in {round(time.time() - t_global, 1)}s")
    print(f"Results → {RESULTS_ROOT}/")


if __name__ == "__main__":
    main()
