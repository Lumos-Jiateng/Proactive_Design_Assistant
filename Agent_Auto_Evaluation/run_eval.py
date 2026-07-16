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
                    revisions_data=None, briefing_data=None):
    """
    Produce a clean eval summary combining VLM scores, rule-based coverage,
    token burden, and any explicit intent revisions.

    Parameters
    ----------
    all_results    : list of per-case eval dicts (from evaluator._parse_response)
    coverage_data  : optional dict from released_dims.json  (rule-based input coverage)
    burden_data    : optional dict from token_burden.json   (user token counts)
    revisions_data : optional list from revisions.json      (intent revision records)
    briefing_data  : optional dict from briefing cache file (briefing token counts)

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

    # ── unrelated, unchanged raw metrics kept as-is (not part of the scoring
    # simplification below): overall/fully-satisfied rates from the raw
    # evaluator output.
    full_cnt_vals= _col("fully_satisfied_count")
    sat_rat_vals = _col("satisfied_ratio")
    full_pcts= [pct(f, t) for f, t in zip(full_cnt_vals, n_total_vals) if t]

    # ── the one scoring rule, used for every score below ─────────────────────
    # Raw VLM scores (0-5) are used AS-IS for COVERED dimensions -- no
    # flooring of 1/2 scores there. But a dimension the agent was never told
    # about (not in released_dim_names, i.e. not communicated to it at any
    # point) scores 0 outright, regardless of what the VLM judge gave it: any
    # apparent match on an uncovered dimension is the agent's own generic/
    # lucky default, not something it was actually given credit for achieving
    # on purpose, so it earns no credit. Explicit dims are always covered
    # (sent via the brief), so this rule only ever bites on latent/creative.
    # All three tiers (explicit/latent/creative) are weighted equally (1.0
    # each) -- no per-tier multiplier -- when combined into the single
    # overall w_score.
    _UNCOVERED_CAP = 0

    released_names = (
        {n.lower() for n in coverage_data.get("released_dim_names", [])}
        if coverage_data else None
    )

    def _score_for(dim_name, raw_score):
        if released_names is not None and dim_name.lower() not in released_names:
            return min(raw_score, _UNCOVERED_CAP)
        return raw_score

    def _avg_and_pct(label=None, asset_only=False):
        """Per-case mean of coverage-capped scores for one tier, averaged
        across all valid cases; returned as both a 0-5 average and a 0-100
        percentage."""
        per_case_means = []
        for r in valid:
            scores = [
                _score_for(s["dimension"], s["score"]) for s in r.get("intent_scores", [])
                if (s.get("is_asset") if asset_only else s.get("label") == label)
            ]
            if scores:
                per_case_means.append(statistics.mean(scores))
        avg = mean(per_case_means)
        pct_val = round(avg / 5 * 100, 1) if avg is not None else None
        return avg, pct_val

    avg_exp_sc, exp_sat_pct = _avg_and_pct(label="explicit")
    avg_lat_sc, lat_sat_pct = _avg_and_pct(label="latent")
    avg_cre_sc, cre_sat_pct = _avg_and_pct(label="creative")
    avg_asset_sc, asset_sat_pct = _avg_and_pct(asset_only=True)

    # ── overall w_score: every dimension weighted equally (1.0). No separate
    # asset penalty -- asset dimensions are already scored per-dimension by
    # the VLM directly against the reference image (see evaluator.py's
    # "ASSET DIMENSIONS" rubric: score 5 only if the reference is clearly
    # incorporated, 0-1 if ignored), and those scores are already part of
    # this same pooled average via their tier (explicit/latent/creative).
    # A blanket global cap on top of that would double-penalize and doesn't
    # add information the per-dimension scores don't already carry.
    w_ratios = []
    for r in valid:
        scores = r.get("intent_scores", [])
        if not scores:
            continue
        w_ratios.append(
            sum(_score_for(s["dimension"], s["score"]) / 5 for s in scores) / len(scores)
        )
    w_score = mean([r * 100 for r in w_ratios])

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
        tg = burden_data.get("total_generated", 0)
        tp = burden_data.get("total_perceived", 0)
        tb_tokens = (briefing_data or {}).get("briefing_tokens", 0)
        n_exp_brief = len((briefing_data or {}).get("explicit_intents", [])) or 1

        # Perception tokens, scoped to ONLY the agent's presentation to the
        # user this round (the reflect step(s): "reflect", or "reflect_text" +
        # "reflect_image" for dual-channel rounds). Excludes "articulate",
        # which re-reads the same round content a second time to decide how
        # to phrase it -- that's real generation-side cost, not new perception
        # of a presentation, so it's deliberately not counted here.
        presentation_perceived = sum(
            s.get("tokens_perceived", 0) for s in burden_data.get("per_step", [])
            if s.get("step", "").startswith("reflect")
        )

        burden_block = {
            "briefing_tokens":        tb_tokens,
            "briefing_tokens_per_explicit": round(tb_tokens / n_exp_brief, 1),
            "interaction_generated":  tg,
            "interaction_perceived":  tp,
            "presentation_perceived_tokens": presentation_perceived,
            "total_generated":        tg + tb_tokens,
            "total_perceived":        tp,
            "per_step": burden_data.get("per_step", []),
            "note": (
                "briefing_tokens = initial brief generation cost (shared baseline). "
                "interaction_generated = tokens the user wrote during interaction steps. "
                "interaction_perceived = tokens the user read across ALL internal steps "
                "(reflect + articulate both re-read the same round content, so this "
                "double-counts). presentation_perceived_tokens = tokens perceived from "
                "the agent's presentation ONLY (reflect step(s) alone) -- the correct "
                "one to use for perception-level cost. "
                "total_generated = briefing + interaction writing. "
                "Text only — image tokens excluded."
            ),
        }
    else:
        burden_block = None

    # ── primary efficiency metric: tokens per discovered preference ───────────
    # total_generated (briefing + interaction) / (released_latent + released_creative)
    # Measures the marginal token cost of surfacing ONE new latent/creative dim.
    # Lower is better. Null when no latent/creative dims were released.
    efficiency_block = None
    if burden_data and coverage_data:
        total_gen_all = burden_data.get("total_generated", 0) + (briefing_data or {}).get("briefing_tokens", 0)
        rel_lat = coverage_data.get("released_latent",  0)
        rel_cre = coverage_data.get("released_creative", 0)
        n_discovered = rel_lat + rel_cre
        tok_per_disc = round(total_gen_all / n_discovered, 1) if n_discovered > 0 else None
        efficiency_block = {
            "tokens_per_discovery":         tok_per_disc,
            "total_generated":              total_gen_all,
            "interaction_generated":        burden_data.get("total_generated", 0),
            "briefing_tokens":              (briefing_data or {}).get("briefing_tokens", 0),
            "n_discovered_latent_creative": n_discovered,
            "note": (
                "tokens_per_discovery uses total_generated (briefing + interaction). "
                "In ours, silence = agreement: users only write about dims they disagree with. "
                "Null when no latent/creative dims were surfaced (infinite cost)."
            ),
        }

    # ── asset-specific satisfaction (multimodal preference exploitation) ─────
    n_asset_vals      = _col("n_asset_dims")
    assets_used_vals  = [r.get("assets_used", "unknown") for r in valid]
    n_asset_refs_vals = _col("n_asset_refs")

    n_asset_total = int(round(statistics.mean(n_asset_vals), 0)) if n_asset_vals else 0

    # Per-dimension breakdown -- one entry per asset-tagged dimension, using
    # the same coverage-gated score as everywhere else (0 if the dimension
    # was never communicated to the agent). Taken from the first valid case
    # (asset dims are the same designer-defined set across checkpoints; only
    # the generated image and its score change).
    per_dimension = []
    if valid:
        for s in valid[0].get("intent_scores", []):
            if s.get("is_asset"):
                gated = _score_for(s["dimension"], s["score"])
                per_dimension.append({
                    "dimension":  s["dimension"],
                    "raw_score":  s["score"],
                    "score":      gated,
                    "satisfied":  gated >= 4,
                    "covered":    released_names is None
                                  or s["dimension"].lower() in released_names,
                    "explanation": s.get("explanation", ""),
                })

    asset_block = {
        "n_asset_dims":       n_asset_total,
        "asset_sat_pct":      asset_sat_pct,
        "avg_asset_score":    avg_asset_sc,
        "n_asset_refs":       int(round(statistics.mean(n_asset_refs_vals), 0)) if n_asset_refs_vals else 0,
        "assets_used_counts": {v: assets_used_vals.count(v) for v in set(assets_used_vals)},
        "per_dimension":      per_dimension,
        "note": (
            "Asset dimensions are multimodal preferences tied to a reference image. "
            "Same scoring rule as everywhere else: raw score used as-is, scored 0 "
            "if the dimension was never communicated to the agent, then averaged over "
            "ALL asset dims. avg_asset_score is on the 0-5 rubric; asset_sat_pct is "
            "that average expressed as a 0-100 percentage (avg/5*100). per_dimension "
            "lists each individual asset-tagged dimension with its own coverage-gated "
            "score, satisfied flag (score>=4), and whether it was ever communicated to "
            "the agent -- the per-dimension detail behind the pooled asset_sat_pct "
            "above. Pipelines with image feedback are expected to outperform "
            "text-only here."
        ),
    } if n_asset_total > 0 else None

    # ── explicit intent revisions ─────────────────────────────────────────────
    # NOTE: `if revisions_data is not None` (not truthy-check) -- an empty
    # list is a legitimate "zero mind-changes happened" result and must still
    # report n_revisions=0, not silently omit this block entirely.
    if revisions_data is not None:
        real_revisions = [r for r in revisions_data
                          if not r.get("blocked") and not r.get("warning")
                          and r.get("applied", True)]
        n_rev       = len(real_revisions)
        n_blocked   = sum(1 for r in revisions_data if r.get("blocked"))
        n_unapplied = sum(1 for r in revisions_data if r.get("applied") is False)
        # Compute per-revision satisfaction from the first valid eval result
        rev_satisfied = 0
        rev_scores_list = []
        if valid and n_rev > 0:
            rev_dims = {r["dimension"].lower() for r in real_revisions}
            all_scores = valid[0].get("intent_scores", [])
            matched = [s for s in all_scores
                       if s["dimension"].lower() in rev_dims
                       or any(rd in s["dimension"].lower() for rd in rev_dims)]
            rev_satisfied = sum(1 for s in matched if s["score"] >= 4)
            rev_scores_list = [{"dimension": s["dimension"],
                                 "score": s["score"],
                                 "explanation": s.get("explanation", "")}
                                for s in matched]
        rev_block = {
            "n_revisions":            n_rev,
            "n_blocked_revisions":    n_blocked,
            "n_unapplied_revisions":  n_unapplied,
            "n_revision_satisfied":   rev_satisfied,
            "revision_satisfied_pct": round(100 * rev_satisfied / n_rev, 1) if n_rev else None,
            "revision_scores":        rev_scores_list,
            "revisions":              revisions_data,
            "note": (
                "n_revisions = user preference changes actually executed mid-interaction "
                "(mind changes applied to the design space). n_blocked_revisions = attempts "
                "that were rejected because they targeted an asset-backed (immutable) "
                "dimension. n_unapplied_revisions = attempts that resolved to a real "
                "dimension on review but were never applied to the design space (e.g. a "
                "since-fixed parsing issue) -- excluded from n_revisions since they did not "
                "affect the generated/evaluated image. revision_satisfied_pct: fraction of "
                "executed revisions scoring ≥4 in the final image. Evaluation uses the "
                "revised (final) values, not the originals."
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
                "creative = distinctive aesthetic vision (equal weight to explicit/latent in w_score)."
            ),
        },
        "vlm_scores": {
            "w_score":            w_score,
            "overall_sat_pct":    mean([r * 100 for r in sat_rat_vals]),
            "fully_sat_pct":      mean(full_pcts),
            "explicit_sat_pct":   exp_sat_pct,
            "latent_sat_pct":     lat_sat_pct,
            "creative_sat_pct":   cre_sat_pct,
            "avg_explicit_score": avg_exp_sc,
            "avg_latent_score":   avg_lat_sc,
            "avg_creative_score": avg_cre_sc,
            "note": (
                "VLM (gpt-5.4 vision) scores each intent 0-5. For COVERED "
                "dimensions, raw scores are used as-is -- 1s and 2s count at face "
                "value, nothing is floored to 0. A dimension never communicated to "
                "the agent (not in released_dim_names) scores 0 outright regardless "
                "of the VLM's raw score, since a match there reflects the agent's "
                "own generic/lucky default rather than something it was actually "
                "given credit for achieving on purpose. The denominator is always "
                "the full dimension count in that tier. avg_*_score is this "
                "coverage-gated average on the 0-5 rubric; *_sat_pct is that same "
                "average expressed as a 0-100 percentage (avg/5*100). w_score pools "
                "ALL dimensions (explicit + latent + creative) with equal weight "
                "(1.0 each, no per-tier multiplier, no asset penalty -- asset dims "
                "are already scored directly against their reference image and folded "
                "into this same pooled average via their tier). overall_sat_pct/"
                "fully_sat_pct are unrelated raw counts (score >=4 / score ==5) kept "
                "for reference, not part of this scoring rule."
            ),
        },
        **({"coverage":           cov_block}        if cov_block        else {}),
        **({"token_burden":       burden_block}     if burden_block     else {}),
        **({"efficiency":         efficiency_block} if efficiency_block else {}),
        **({"asset_scores":       asset_block}      if asset_block      else {}),
        **({"intent_revisions":   rev_block}        if rev_block        else {}),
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
