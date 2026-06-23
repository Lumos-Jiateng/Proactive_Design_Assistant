#!/usr/bin/env python3
"""
Evaluate generated images from any pipeline against full designer intents.

Examples:
  # Original dataset (by index):
  python run_eval.py --pipeline-dir ../Agent_Ours/outputs

  # Testing dataset (single entry across explicit% levels):
  python run_eval.py --pipeline-dir results/10pct/agent_ours \
      --testing-json /path/to/10pct/banners_advertisements_solutions.json
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
import time
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.config import LLM_PROXY_API_KEY, EVAL_MODEL, MAX_ENTRIES
from shared.llm_client import ProxyClient
from shared.data_loader import load_designers, load_testing_entry, get_intents, load_assets_mapping
from evaluator import DesignEvaluator

sys.path.insert(0, str(ROOT / "User_Modeling" / "User_agent"))
from user_agent import DesignerUserAgent


def _make_user_agent(designer_data, assets_map):
    """Lightweight UserAgent with no LLM client — only for intents/asset lookup."""
    return DesignerUserAgent(
        client=None,
        designer_data=designer_data,
        assets_map=assets_map,
    )


def make_mock_client():
    import random

    class _Mock:
        text_model = "mock-eval"
        image_model = "mock-image"

        def chat(self, messages, model=None):
            return (
                "INTENT SCORES:\n"
                "- spring relaunch clarity: 4/5 — Well represented through color and mood\n"
                "- conversion to shop: 3/5 — CTA button present but not prominent\n"
                "- premium brand positioning: 4/5 — Clean, refined aesthetic\n"
                "ASSETS USED: partial — One reference asset loosely reflected.\n"
                f"SATISFIED COUNT: 2 / 3\n"
                "FULLY SATISFIED COUNT: 0 / 3\n"
                "OVERALL ASSESSMENT: The design adequately captures the main intent. "
                "Some latent preferences around typography could be better addressed."
            )

        def generate_image(self, *a, **kw):
            pass
    return _Mock()


def eval_directory(pipeline_dir, designers, evaluator, output_dir, assets_map, k_tag=""):
    """Evaluate all case_XXX/ subdirs in pipeline_dir."""
    pipeline_dir = Path(pipeline_dir)
    output_dir   = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    case_dirs = sorted(pipeline_dir.glob("case_???"))
    if not case_dirs:
        print(f"  No case_XXX/ directories found in {pipeline_dir}")
        return []

    designer_by_idx = {i: d for i, d in enumerate(designers)}
    eval_results = []

    for case_dir in case_dirs:
        case_num = int(case_dir.name.split("_")[1])
        designer_data = designer_by_idx.get(case_num)
        if designer_data is None:
            print(f"  [SKIP] {case_dir.name}: no designer data for index {case_num}")
            continue

        image_path = case_dir / "final_image.png"
        if not image_path.exists():
            print(f"  [SKIP] {case_dir.name}: no final_image.png")
            continue

        ua = _make_user_agent(designer_data, assets_map)
        intents_text = ua.get_all_intents_text()
        asset_refs   = ua.get_asset_refs_for_eval()

        prefix = f"[{k_tag}] " if k_tag else ""
        n_explicit = len(get_intents(designer_data["design"], labels=["explicit"]))
        n_latent   = len(get_intents(designer_data["design"], labels=["latent"]))
        n_creative = len(get_intents(designer_data["design"], labels=["creative"]))
        print(
            f"  {prefix}Evaluating {case_dir.name} "
            f"(designer {designer_data['designer_id']} {designer_data['archetype']})  "
            f"intents: {n_explicit}exp / {n_latent}lat / {n_creative}cre  "
            f"assets: {len(asset_refs)}"
        )

        try:
            result = evaluator.evaluate(image_path, intents_text, designer_data,
                                        asset_refs=asset_refs)
            result["case_idx"] = case_num
            result["pipeline_dir"] = str(pipeline_dir)
            (output_dir / f"{case_dir.name}_eval.json").write_text(json.dumps(result, indent=2))
            eval_results.append(result)

            n     = result.get("n_intents", 0)
            sat   = result.get("satisfied_count", "?")
            full  = result.get("fully_satisfied_count", "?")
            exp_s = result.get("explicit_satisfied", "?")
            n_exp = result.get("n_explicit", "?")
            lat_s = result.get("latent_satisfied", "?")
            n_lat = result.get("n_latent", "?")
            cre_s = result.get("creative_satisfied", "?")
            n_cre = result.get("n_creative", "?")
            w_rat = result.get("weighted_satisfied_ratio", "?")
            a_use = result.get("assets_used", "?")
            print(f"         OK  sat={sat}/{n}  full={full}/{n}  "
                  f"exp={exp_s}/{n_exp}  lat={lat_s}/{n_lat}  cre={cre_s}/{n_cre}  "
                  f"weighted_ratio={w_rat}  assets={a_use}")
        except Exception as e:
            print(f"         ERR {e}", file=sys.stderr)
            traceback.print_exc()

    return eval_results


def compute_summary(all_results, coverage_data=None, burden_data=None,
                    revisions_data=None):
    """
    Produce a clean eval summary combining VLM scores, rule-based coverage,
    token burden, and any explicit intent revisions.

    Parameters
    ----------
    all_results    : list of per-case eval dicts (from evaluator._parse_response)
    coverage_data  : optional dict from released_dims.json  (rule-based input coverage)
    burden_data    : optional dict from token_burden.json   (user token counts)
    revisions_data : optional list from revisions.json      (intent revision records)

    All percentage fields are in 0–100 scale.
    Average scores (avg_*_score) remain on the original 0–5 rubric.
    """
    valid = [r for r in all_results if r.get("satisfied_count", -1) >= 0]
    if not valid:
        return {"n_cases": 0}

    def _col(key):   return [r[key] for r in valid if r.get(key) is not None]
    def mean(lst):   return round(statistics.mean(lst), 1)  if lst else None
    def pct(sat, n): return round(100 * sat / n, 1)         if n   else None

    # ── intent counts (from eval result — what the VLM actually scored) ──────
    n_total_vals = _col("n_intents")
    n_exp_vals   = _col("n_explicit")
    n_lat_vals   = _col("n_latent")
    n_cre_vals   = _col("n_creative")

    n_total = round(statistics.mean(n_total_vals), 0) if n_total_vals else 0
    n_exp   = round(statistics.mean(n_exp_vals),   0) if n_exp_vals   else 0
    n_lat   = round(statistics.mean(n_lat_vals),   0) if n_lat_vals   else 0
    n_cre   = round(statistics.mean(n_cre_vals),   0) if n_cre_vals   else 0

    # ── VLM satisfaction rates (0–100) ───────────────────────────────────────
    exp_sat_vals = _col("explicit_satisfied")
    lat_sat_vals = _col("latent_satisfied")
    cre_sat_vals = _col("creative_satisfied")
    sat_cnt_vals = _col("satisfied_count")
    full_cnt_vals= _col("fully_satisfied_count")
    w_rat_vals   = _col("weighted_satisfied_ratio")
    sat_rat_vals = _col("satisfied_ratio")

    exp_pcts = [pct(e, n) for e, n in zip(exp_sat_vals, n_exp_vals) if n]
    lat_pcts = [pct(l, n) for l, n in zip(lat_sat_vals, n_lat_vals) if n]
    cre_pcts = [pct(c, n) for c, n in zip(cre_sat_vals, n_cre_vals) if n]
    full_pcts= [pct(f, t) for f, t in zip(full_cnt_vals, n_total_vals) if t]

    avg_exp_sc = mean(_col("avg_explicit_score"))
    avg_lat_sc = mean(_col("avg_latent_score"))
    avg_cre_sc = mean(_col("avg_creative_score"))

    # ── rule-based input coverage (0–100) ────────────────────────────────────
    if coverage_data:
        tot_cov = round(100 * coverage_data.get("exploration_ratio",    0), 1)
        exp_cov = round(100 * coverage_data.get("explicit_exploration",  0), 1)
        lat_cov = round(100 * coverage_data.get("latent_exploration",    0), 1)
        cre_cov = round(100 * coverage_data.get("creative_exploration",  0), 1)
        cov_block = {
            "total_coverage_pct":    tot_cov,
            "explicit_coverage_pct": exp_cov,
            "latent_coverage_pct":   lat_cov,
            "creative_coverage_pct": cre_cov,
            "note": (
                "Fraction of designer's intent dimensions communicated to the agent "
                "as input. Explicit dims are always 100% (sent via the brief). "
                "Latent/creative dims are released only when the user explicitly "
                "mentions them during interaction (rule-based text scan)."
            ),
        }
    else:
        cov_block = None

    # ── token burden (0-based totals) ────────────────────────────────────────
    if burden_data:
        burden_block = {
            "total_generated": burden_data.get("total_generated", 0),
            "total_perceived": burden_data.get("total_perceived", 0),
            "total_burden":    burden_data.get("total_burden",    0),
            "per_step":        burden_data.get("per_step",        []),
            "note": (
                "Tokens the user generated (wrote) and perceived (read) across all "
                "interaction steps. Text only — image tokens excluded."
            ),
        }
    else:
        burden_block = None

    # ── explicit intent revisions ─────────────────────────────────────────────
    if revisions_data:
        rev_block = {
            "n_revisions": len(revisions_data),
            "revisions":   revisions_data,
            "note": (
                "Explicit intent values the user revised mid-interaction. "
                "Evaluation uses the revised (final) values, not the originals."
            ),
        }
    else:
        rev_block = None

    return {
        "n_cases": len(valid),
        "intent_counts": {
            "total":    int(n_total),
            "explicit": int(n_exp),
            "latent":   int(n_lat),
            "creative": int(n_cre),
            "note": (
                "Number of intent dimensions evaluated by the VLM judge. "
                "explicit = stated in brief; latent = unstated preferences; "
                "creative = distinctive aesthetic vision (weighted 1.5× in w_score)."
            ),
        },
        "vlm_scores": {
            "w_score":              mean([r * 100 for r in w_rat_vals]),
            "overall_sat_pct":      mean([r * 100 for r in sat_rat_vals]),
            "fully_sat_pct":        mean(full_pcts),
            "explicit_sat_pct":     mean(exp_pcts),
            "latent_sat_pct":       mean(lat_pcts),
            "creative_sat_pct":     mean(cre_pcts),
            "avg_explicit_score":   avg_exp_sc,
            "avg_latent_score":     avg_lat_sc,
            "avg_creative_score":   avg_cre_sc,
            "note": (
                "VLM (gpt-5.4 vision) scores each intent 0–5. "
                "satisfied = score ≥ 4. "
                "w_score weights creative intents 1.5× and applies an asset penalty "
                "if reference assets are ignored. All pct fields are 0–100. "
                "avg_*_score fields remain on the 0–5 rubric."
            ),
        },
        **({"coverage":      cov_block}  if cov_block  else {}),
        **({"token_burden":  burden_block} if burden_block else {}),
        **({"intent_revisions": rev_block}  if rev_block  else {}),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate pipeline outputs with VLM")
    parser.add_argument("--pipeline-dir", required=True,
                        help="Path to a pipeline's outputs/ directory")
    parser.add_argument("--output-dir", default="eval_results")
    parser.add_argument("--k", nargs="*", type=int, default=None,
                        help="K values if pipeline has K3/K5/K8 subdirs")
    parser.add_argument("--testing-json", default=None,
                        help="Path to a resampled testing JSON (load_testing_entry, entry_idx=0)")
    parser.add_argument("--entry-idx", type=int, default=0,
                        help="Entry index in testing JSON (default 0)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        client = make_mock_client()
        print("[dry-run] Mock evaluator active.")
    else:
        if not LLM_PROXY_API_KEY:
            print("ERROR: LLM_PROXY_API_KEY not set.")
            sys.exit(1)
        client = ProxyClient()

    evaluator  = DesignEvaluator(client, eval_model=EVAL_MODEL)
    assets_map = load_assets_mapping()

    if args.testing_json:
        designers = load_testing_entry(args.testing_json, entry_idx=args.entry_idx)
    else:
        designers = load_designers(max_entries=MAX_ENTRIES)

    pipeline_dir = Path(args.pipeline_dir)
    output_dir   = Path(args.output_dir)
    t_start = time.time()

    if args.k:
        all_summaries = {}
        for k in args.k:
            k_dir = pipeline_dir / f"K{k}"
            if not k_dir.exists():
                print(f"[SKIP] {k_dir} not found")
                continue
            print(f"\n=== K={k} ===")
            k_out = output_dir / f"K{k}"
            results = eval_directory(k_dir, designers, evaluator, k_out, assets_map,
                                     k_tag=f"K={k}")
            summary = compute_summary(results)
            all_summaries[f"K{k}"] = summary
            print(f"  Summary K={k}: {summary}")

        (output_dir / "eval_summary.json").write_text(json.dumps(all_summaries, indent=2))
    else:
        results = eval_directory(pipeline_dir, designers, evaluator, output_dir, assets_map)
        summary = compute_summary(results)
        print(f"\nSummary: {summary}")
        summary["cases"] = results
        (output_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nEvaluation done in {round(time.time() - t_start, 1)}s  →  {output_dir}/eval_summary.json")


if __name__ == "__main__":
    main()
