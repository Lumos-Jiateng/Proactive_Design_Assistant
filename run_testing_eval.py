#!/usr/bin/env python3
"""
Testing pipeline runner — one case per explicit% level, all pipelines.

For each explicit% level (10, 30, 50, 70), loads entry_idx=0 of
banners_advertisements_solutions.json and runs case_001 through every
pipeline variant. Each pipeline call retries indefinitely on any error.

Results layout:
  Results/{pct}_explicit/
    briefings/                                  — shared briefing cache (one per designer×level)
    no_interaction/                             — case_001/ + results.json
    text_only_caption/K1/ K3/ K5/              — multi-round; user sees text caption feedback
    text_only_clarification/K1/ K3/ K5/        — evolving text-only clarification Q&A (no images)
    text_only_crystallization/K1/ K3/ K5/      — crystallization text graph, no image anchoring
    image_only/K1/ K3/ K5/                     — multi-round; user sees rendered image feedback
    text_and_image_clarification/K1/ K3/ K5/   — clarification questions + image feedback
    text_and_image_crystallization/K1/ K3/ K5/ — crystallization + image anchoring (full ours)
    eval/                                       — evaluation outputs

Usage:
  python run_testing_eval.py
  python run_testing_eval.py --pct 10 30      # specific levels
  python run_testing_eval.py --eval-only      # skip generation, re-run eval
  python run_testing_eval.py --dry-run        # mock client, no API calls
"""
from __future__ import annotations

import argparse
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
from Agent_Baseline.engine import DesignerAgent
from Agent_Baseline.presentations import PRESENTATIONS

TESTING_DIR  = ROOT / "User_Modeling" / "resampling" / "testing"
RESULTS_ROOT = ROOT / "Results"
BRIEF_DIR    = ROOT / "User_Modeling" / "User_agent" / "briefings"
TARGET_JSON  = "banners_advertisements_solutions.json"
ENTRY_IDX    = 0
ONLY_CASE    = 3          # run case_003 only (designer index 3)
PCT_LEVELS   = [10, 30, 50, 70]

# Pipeline name -> presentation strategy name (Agent_Baseline/presentations/).
# Every pipeline is built the same way: engine.DesignerAgent(client,
# PRESENTATIONS[presentation_name], output_dir, k_checkpoints). The strategy
# itself owns everything pipeline-specific (its round algorithm, its
# checkpoint_offset, and its user_guide).
PIPELINE_PRESENTATION = {
    "no_interaction":                "no_interaction",
    "text_only_caption":              "caption",
    "text_only_clarification":        "text_only_clarification",
    "text_only_crystallization":      "text_only_crystallization",
    "image_only":                     "image_only",
    "text_and_image_caption":         "caption_and_image",
    "text_and_image_clarification":   "text_and_image_clarification",
    "text_and_image_crystallization": "text_and_image_crystallization",
}
PIPELINES = list(PIPELINE_PRESENTATION)

# K = number of user feedback turns collected. no_interaction is the only K=0
# pipeline (absent here means no_interaction's engine call passes no checkpoints).
MULTI_ROUND_K_CHECKPOINTS = {
    pipe_key: [1, 3, 5] for pipe_key in PIPELINES if pipe_key != "no_interaction"
}

# Expanded display order (K-variants listed separately)
DISPLAY_PIPELINES = []
for _p in PIPELINES:
    if _p in MULTI_ROUND_K_CHECKPOINTS:
        for _k in MULTI_ROUND_K_CHECKPOINTS[_p]:
            DISPLAY_PIPELINES.append(f"{_p}/K{_k}")
    else:
        DISPLAY_PIPELINES.append(_p)

# Retry parameters
_RETRY_INIT_WAIT  = 20    # seconds before first retry
_RETRY_MAX_WAIT   = 300   # cap at 5 min between retries


def _make_agent(pipe_key, client, out_dir):
    presentation = PRESENTATIONS[PIPELINE_PRESENTATION[pipe_key]]
    k_checkpoints = MULTI_ROUND_K_CHECKPOINTS.get(pipe_key)
    return DesignerAgent(client, presentation, output_dir=str(out_dir),
                         k_checkpoints=k_checkpoints)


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

            # Save structured intent selection log (Part 1 of all two-part responses)
            selections = ua.get_intent_selections()
            (case_dir_path / "intent_selections.json").write_text(
                json.dumps(selections, indent=2)
            )

            # Save revised intent profile if any revisions occurred
            if revisions:
                revised_intents = ua.get_all_intents()
                (case_dir_path / "revised_intents.json").write_text(
                    json.dumps(revised_intents, indent=2)
                )

            # Enhance conversation.json with full user-side prompt context
            from shared.conversation import inject_user_detail
            call_log = ua.get_call_log()
            conv_path = case_dir_path / "conversation.json"
            if call_log and conv_path.exists():
                try:
                    conv = json.loads(conv_path.read_text())
                    enhanced = inject_user_detail(conv, call_log)
                    conv_path.write_text(json.dumps(enhanced, indent=2))
                except Exception as _e:
                    print(f"    [warn] conversation expansion failed: {_e}")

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

        # Skip if already completed
        if pipe_key in MULTI_ROUND_K_CHECKPOINTS:
            ks = MULTI_ROUND_K_CHECKPOINTS[pipe_key]
            all_done = all(
                (out_dir / f"case_{case_idx:03d}" / f"checkpoint_K{k}" / "final_image.png").exists()
                for k in ks
            )
            already_done = all_done
            done_img = out_dir / f"case_{case_idx:03d}" / f"checkpoint_K{max(ks)}" / "final_image.png"
        else:
            done_img = out_dir / f"case_{case_idx:03d}" / "final_image.png"
            already_done = done_img.exists()

        if already_done:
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

def _eval_one(pipe_display_key, data_dir, img_path, eval_out, case_dir_name,
              evaluator, designer, base_intents, asset_refs, compute_summary,
              briefing_data=None):
    """
    Evaluate one (pipeline, checkpoint) combination.

    data_dir     : directory containing released_dims.json / token_burden.json / revisions.json
    img_path     : Path to final_image.png for this checkpoint
    eval_out     : eval output directory for this display key
    Returns      : summary dict, or None on fatal error
    """
    eval_out.mkdir(parents=True, exist_ok=True)
    eval_file = eval_out / f"{case_dir_name}_eval.json"
    case_idx  = int(case_dir_name.split("_")[1])

    def _load_json(path, default):
        if path.exists():
            try:
                return json.loads(path.read_text())
            except Exception:
                pass
        return default

    released_data  = _load_json(data_dir / "released_dims.json", {})
    revisions_data = _load_json(data_dir / "revisions.json", [])
    burden_data    = _load_json(data_dir / "token_burden.json", None)

    # Use revised intent profile if revisions occurred at this checkpoint
    revised_path = data_dir / "revised_intents.json"
    if revised_path.exists():
        try:
            revised = json.loads(revised_path.read_text())
            intents = "\n".join(
                f"[{i['label']}/{i['layer']}] {i['dimension']}: {i['choice']}"
                for i in revised
            )
            print(f"  [eval] {pipe_display_key} (using revised intents, "
                  f"{len(revisions_data)} revision(s))")
        except Exception:
            intents = base_intents
    else:
        intents = base_intents

    # Return cached result if it exists and is valid
    if eval_file.exists():
        try:
            cached  = json.loads(eval_file.read_text())
            summary = compute_summary([cached], coverage_data=released_data,
                                      burden_data=burden_data,
                                      revisions_data=revisions_data,
                                      briefing_data=briefing_data)
            (eval_out / "eval_summary.json").write_text(json.dumps(summary, indent=2))
            w   = summary.get("vlm_scores", {}).get("w_score", "?")
            ex  = summary.get("vlm_scores", {}).get("explicit_sat_pct", "?")
            la  = summary.get("vlm_scores", {}).get("latent_sat_pct", "?")
            cr  = summary.get("vlm_scores", {}).get("creative_sat_pct", "?")
            cov = summary.get("coverage",   {}).get("total_coverage_pct", "?")
            ef  = summary.get("efficiency", {})
            gen = ef.get("total_generated", "?")
            tpd = ef.get("tokens_per_discovery", None)
            tpd_str = str(tpd) if tpd is not None else "inf"
            print(f"  [eval] {pipe_display_key}")
            print(f"         w_score={w}  exp={ex}%  lat={la}%  cre={cr}%  "
                  f"cov={cov}%  gen={gen}tok  tok/disc={tpd_str}")
            return summary
        except Exception:
            pass  # corrupt cache -- re-evaluate

    print(f"  [eval] {pipe_display_key}")
    try:
        result = evaluator.evaluate(img_path, intents, designer, asset_refs=asset_refs)
        result["case_idx"] = case_idx
        result["pipeline"] = pipe_display_key

        # Model-based: of released dims, how many satisfied?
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
                                  revisions_data=revisions_data,
                                  briefing_data=briefing_data)
        (eval_out / "eval_summary.json").write_text(json.dumps(summary, indent=2))

        w   = summary.get("vlm_scores", {}).get("w_score", "?")
        ex  = summary.get("vlm_scores", {}).get("explicit_sat_pct", "?")
        la  = summary.get("vlm_scores", {}).get("latent_sat_pct", "?")
        cr  = summary.get("vlm_scores", {}).get("creative_sat_pct", "?")
        cov = summary.get("coverage",   {}).get("total_coverage_pct", "?")
        ef  = summary.get("efficiency", {})
        gen = ef.get("total_generated", "?")
        tpd = ef.get("tokens_per_discovery", None)
        tpd_str = str(tpd) if tpd is not None else "inf"
        print(f"         w_score={w}  exp={ex}%  lat={la}%  cre={cr}%  "
              f"cov={cov}%  gen={gen}tok  tok/disc={tpd_str}")
        return summary
    except Exception as e:
        print(f"         ERR: {e}", file=sys.stderr)
        traceback.print_exc()
        return None


def run_evaluation(designers, assets_map, client, results_dir, case_idx, pipelines=None):
    pipelines = pipelines or PIPELINES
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

    # Load shared briefing cache for token accounting
    briefing_data = None
    from shared.data_loader import get_intents
    brief_id = (
        f"{Path(designer.get('source_json', 'banners_advertisements_solutions')).stem}"
        f"__{designer['entry_idx']}__{designer['designer_id']}"
        f"__{len(get_intents(designer['design'], labels=['explicit']))}explicit"
    )
    brief_cache_path = BRIEF_DIR / f"{brief_id}.json"
    if brief_cache_path.exists():
        try:
            briefing_data = json.loads(brief_cache_path.read_text())
        except Exception:
            pass

    all_summaries = {}
    case_dir_name = f"case_{case_idx:03d}"

    for pipe_key in pipelines:
        pipe_out = results_dir / pipe_key

        if pipe_key in MULTI_ROUND_K_CHECKPOINTS:
            # Multi-round: evaluate each checkpoint separately
            for k in MULTI_ROUND_K_CHECKPOINTS[pipe_key]:
                ck_dir = pipe_out / case_dir_name / f"checkpoint_K{k}"
                img    = ck_dir / "final_image.png"
                if not img.exists():
                    continue
                display_key = f"{pipe_key}/K{k}"
                eval_out    = results_dir / "eval" / display_key
                summary = _eval_one(display_key, ck_dir, img, eval_out, case_dir_name,
                                    evaluator, designer, base_intents, asset_refs,
                                    compute_summary, briefing_data=briefing_data)
                if summary is not None:
                    all_summaries[display_key] = summary
        else:
            # Single-outcome pipelines: one final_image.png in case dir
            img = pipe_out / case_dir_name / "final_image.png"
            if not img.exists():
                continue
            data_dir = pipe_out / case_dir_name
            eval_out = results_dir / "eval" / pipe_key
            summary = _eval_one(pipe_key, data_dir, img, eval_out, case_dir_name,
                                evaluator, designer, base_intents, asset_refs,
                                compute_summary, briefing_data=briefing_data)
            if summary is not None:
                all_summaries[pipe_key] = summary

    (results_dir / "eval" / "all_pipelines_summary.json").write_text(
        json.dumps(all_summaries, indent=2)
    )
    return all_summaries


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--pct", nargs="*", type=int, default=None,
                        help="Explicit%% levels (default: 10 30 50 70)")
    parser.add_argument("--case", type=int, default=ONLY_CASE,
                        help=f"Designer case index to run (default: {ONLY_CASE})")
    parser.add_argument("--eval-only", action="store_true",
                        help="Skip generation; re-run evaluation only")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--k", nargs="*", type=int, default=None,
                        help="K checkpoints for every multi-round pipeline (default: 1 3 5)")
    parser.add_argument("--pipelines", nargs="*", default=None,
                        choices=PIPELINES,
                        help="Subset of pipeline keys to run (default: all 8)")
    args = parser.parse_args()

    pct_levels = args.pct if args.pct else PCT_LEVELS
    case_idx_override = args.case
    pipelines_to_run = args.pipelines if args.pipelines else PIPELINES

    if args.k:
        for pipe_key in MULTI_ROUND_K_CHECKPOINTS:
            MULTI_ROUND_K_CHECKPOINTS[pipe_key] = sorted(args.k)

    DISPLAY_PIPELINES[:] = []
    for _p in pipelines_to_run:
        if _p in MULTI_ROUND_K_CHECKPOINTS:
            for _k in MULTI_ROUND_K_CHECKPOINTS[_p]:
                DISPLAY_PIPELINES.append(f"{_p}/K{_k}")
        else:
            DISPLAY_PIPELINES.append(_p)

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
          f"{len(pipelines_to_run)} pipelines\n")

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
                           pipelines_to_run, case_idx_override, dry_run=args.dry_run)

        print(f"  Running evaluation for {pct}% level…")
        summaries = run_evaluation(designers, assets_map, client, results_dir,
                                   case_idx_override, pipelines=pipelines_to_run)

        print(f"\n  Summary — {pct}% explicit:")
        print(f"  {'pipeline':<35}  {'w_score':>8}  {'exp%':>6}  {'lat%':>6}  "
              f"{'cre%':>6}  {'cov%':>6}  {'gen':>6}  {'tok/disc':>9}")
        print(f"  {'-'*87}")
        for pk in DISPLAY_PIPELINES:
            s   = summaries.get(pk, {})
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


if __name__ == "__main__":
    main()
