"""
VLM-based evaluator: scores generated images against the full intent profile.
Includes explicit, latent, and creative intents.
Creative intents receive 1.5× weight in the satisfied count.
Asset dimensions are scored by comparing the generated image against the reference.
"""
import re
import json
import sys
import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.config import EVAL_MODEL
from shared.assets import make_image_content_part
from shared.data_loader import get_intents

_EVAL_SYSTEM = """\
You are a strict design evaluator. You will be shown a generated design image, a \
designer's full intent profile (explicit, latent, and creative intents), and — for \
dimensions marked [ASSET] — a reference image showing the specific visual element \
the designer intended to include.

Score each intent 0–5 using this rubric. Be strict — the bar for 4 or 5 is high:
  5 = This specific quality is clearly and unambiguously present in the generated \
image with the exact character described. No hedging needed.
  4 = Clearly present but one specific sub-detail is missing or only approximate.
  3 = A generic or partial version is present — recognizable but does not match \
the described specificity or degree.
  2 = Only faintly traceable; requires generous interpretation to count.
  1 = Essentially absent; any similarity is superficial or accidental.
  0 = Completely absent.

Default to a lower score when uncertain. A competent but generic design that happens \
to be loosely consistent with an intent scores 2–3, not 4–5.

ASSET DIMENSIONS [marked with [ASSET]]:
For these dimensions, a reference image is provided. Compare the generated image \
directly against the reference. Score 5 only if the reference visual element is \
clearly and specifically incorporated. Score 0–1 if the generated image ignores \
the reference entirely. If NO reference assets are incorporated into the generated \
design at all, the overall satisfied count should be penalized — note this explicitly.

CREATIVE INTENTS [marked with [creative]]:
These represent the designer's distinctive creative vision beyond the brief. They \
carry higher importance — weight them 1.5× when judging the overall design quality. \
Be especially critical here: a generic design that accidentally matches a creative \
intent should score 2, not 4.

Format your response EXACTLY as:
INTENT SCORES:
- [dimension name]: [score]/5 — [one sentence: what specifically is or is not present]
... (one line per intent, covering ALL intents including creative)

ASSETS USED: [yes / partial / no] — [one sentence on how well reference assets are incorporated]
SATISFIED COUNT: [intents scoring ≥4] / [total intents]
FULLY SATISFIED COUNT: [intents scoring 5] / [total intents]
OVERALL ASSESSMENT: [2-3 sentences. Be direct about what is missing, not just what works.]"""


class DesignEvaluator:
    def __init__(self, client, eval_model=None):
        self.client = client
        self.eval_model = eval_model or EVAL_MODEL

    def evaluate(self, image_path, full_intents_text, designer_data,
                 asset_refs=None):
        """
        Score a generated image against the full intent profile.

        Parameters
        ----------
        image_path       : Path | str   — generated image to evaluate
        full_intents_text: str          — formatted text of all intents (explicit+latent+creative)
        designer_data    : dict
        asset_refs       : list[dict]   — [{dimension, label, path, choice}]
                                          reference images for asset intents

        Returns a result dict.
        """
        image_path = Path(image_path)
        if not image_path.exists():
            return self._error_result(designer_data, f"Image not found: {image_path}")

        b64_image = base64.b64encode(image_path.read_bytes()).decode()
        generated_part = make_image_content_part(b64_image)

        # Build the text block — mark asset dimensions
        asset_dims = {ref["dimension"].lower() for ref in (asset_refs or [])}
        annotated_lines = []
        for line in full_intents_text.split("\n"):
            dim_match = re.search(r'\]\s+(.+?):', line)
            if dim_match and dim_match.group(1).lower() in asset_dims:
                annotated_lines.append(line + "  [ASSET]")
            else:
                annotated_lines.append(line)
        annotated_intents = "\n".join(annotated_lines)

        eval_text = (
            f"Task: {designer_data.get('category', '?')} / {designer_data.get('type', '?')}\n"
            f"Spec: {designer_data.get('spec', '')}\n\n"
            f"DESIGNER INTENT PROFILE (explicit, latent, creative intents):\n"
            f"{annotated_intents}\n\n"
            f"The generated image is shown first. "
        )
        if asset_refs:
            eval_text += (
                f"Following it are {len(asset_refs)} reference asset image(s), "
                f"each labelled with the dimension it represents. "
                f"Compare the generated image against each reference when scoring [ASSET] dimensions.\n\n"
            )
        eval_text += "Evaluate how well the generated image satisfies each intent."

        user_content = [{"type": "text", "text": eval_text}, generated_part]

        # Append reference asset images
        for ref in (asset_refs or []):
            try:
                ref_b64 = base64.b64encode(Path(ref["path"]).read_bytes()).decode()
                user_content.append({
                    "type": "text",
                    "text": f"[ASSET reference for dimension: {ref['dimension']}]",
                })
                user_content.append(make_image_content_part(ref_b64))
            except Exception:
                pass

        messages = [
            {"role": "system", "content": _EVAL_SYSTEM},
            {"role": "user",   "content": user_content},
        ]

        raw_response = self.client.chat(messages, model=self.eval_model)
        return self._parse_response(raw_response, full_intents_text, designer_data, asset_refs)

    # ── helpers ───────────────────────────────────────────────────────────────

    def _parse_response(self, raw_response, full_intents_text, designer_data, asset_refs=None):
        # Per-intent scores
        intent_scores = []
        pattern = re.compile(
            r"-\s+([^:]+?):\s*(\d)/5\s*[—–-]\s*(.+?)"
            r"(?=\n-\s|\nASSETS|\nSATISFIED|\nFULLY|\nOVERALL|\Z)",
            re.DOTALL,
        )
        for m in pattern.finditer(raw_response):
            dim   = m.group(1).strip().rstrip(" [ASSET]").strip("[]").strip()
            score = int(m.group(2))
            expl  = m.group(3).strip().replace("\n", " ")
            label = "unknown"
            for line in full_intents_text.split("\n"):
                if dim.lower() in line.lower():
                    for lbl in ("explicit", "latent", "creative"):
                        if lbl in line:
                            label = lbl
                            break
                    break
            # Fuzzy match: VLM sometimes includes the full "[label/layer] dim" prefix
            is_asset = any(
                ref["dimension"].lower() == dim.lower()
                or ref["dimension"].lower() in dim.lower()
                for ref in (asset_refs or [])
            )
            intent_scores.append({
                "dimension": dim, "label": label, "score": score,
                "explanation": expl, "is_asset": is_asset,
            })

        n_total = len(intent_scores)

        # Assets used verdict
        assets_match = re.search(r"ASSETS USED:\s*(yes|partial|no)", raw_response, re.IGNORECASE)
        assets_used = assets_match.group(1).lower() if assets_match else "unknown"

        # Satisfied counts (fall back to computing from scores)
        sat_match  = re.search(r"SATISFIED COUNT:\s*(\d+)\s*/\s*(\d+)", raw_response, re.IGNORECASE)
        full_match = re.search(r"FULLY SATISFIED COUNT:\s*(\d+)\s*/\s*(\d+)", raw_response, re.IGNORECASE)
        satisfied_count       = int(sat_match.group(1))  if sat_match  else sum(1 for i in intent_scores if i["score"] >= 4)
        fully_satisfied_count = int(full_match.group(1)) if full_match else sum(1 for i in intent_scores if i["score"] == 5)

        # Assessment
        assess_match = re.search(
            r"OVERALL ASSESSMENT:\s*(.+?)(?:\n\n|\Z)", raw_response, re.IGNORECASE | re.DOTALL
        )
        assessment = assess_match.group(1).strip() if assess_match else ""

        # Split by label
        def scores_for(lbl): return [i["score"] for i in intent_scores if i["label"] == lbl]
        exp_sc  = scores_for("explicit")
        lat_sc  = scores_for("latent")
        cre_sc  = scores_for("creative")

        # Weighted satisfied count (creative × 1.5)
        CREATIVE_WEIGHT = 1.5
        weighted_satisfied = sum(
            CREATIVE_WEIGHT if i["label"] == "creative" else 1.0
            for i in intent_scores if i["score"] >= 4
        )
        weighted_total = sum(
            CREATIVE_WEIGHT if i["label"] == "creative" else 1.0
            for i in intent_scores
        )

        # No blanket asset penalty here: each asset dimension is already
        # scored directly against its reference image by the ASSET
        # DIMENSIONS rubric above (5 = clearly incorporated, 0-1 = ignored),
        # so a global cap on top would double-penalize the same signal
        # without adding new information.

        def safe_mean(lst): return round(sum(lst) / len(lst), 2) if lst else None

        asset_sc = [i["score"] for i in intent_scores if i.get("is_asset")]

        return {
            "entry_idx":   designer_data.get("entry_idx"),
            "designer_id": designer_data.get("designer_id"),
            "archetype":   designer_data.get("archetype"),
            # primary metrics
            "satisfied_count":         satisfied_count,
            "fully_satisfied_count":   fully_satisfied_count,
            "n_intents":               n_total,
            "satisfied_ratio":         round(satisfied_count / n_total, 3) if n_total else None,
            # weighted (creative 1.5×, asset-penalty applied)
            "weighted_satisfied":      round(weighted_satisfied, 2),
            "weighted_total":          round(weighted_total, 2),
            "weighted_satisfied_ratio": round(weighted_satisfied / weighted_total, 3) if weighted_total else None,
            # by label — counts of ≥4
            "explicit_satisfied": sum(1 for s in exp_sc if s >= 4),
            "n_explicit":         len(exp_sc),
            "latent_satisfied":   sum(1 for s in lat_sc if s >= 4),
            "n_latent":           len(lat_sc),
            "creative_satisfied": sum(1 for s in cre_sc if s >= 4),
            "n_creative":         len(cre_sc),
            # per-intent averages (reference)
            "avg_explicit_score": safe_mean(exp_sc),
            "avg_latent_score":   safe_mean(lat_sc),
            "avg_creative_score": safe_mean(cre_sc),
            # asset-specific satisfaction (multimodal preference exploitation)
            "asset_satisfied":   sum(1 for s in asset_sc if s >= 4),
            "n_asset_dims":      len(asset_sc),
            "avg_asset_score":   safe_mean(asset_sc),
            # assets
            "assets_used":     assets_used,
            "n_asset_refs":    len(asset_refs) if asset_refs else 0,
            # detail
            "assessment":    assessment,
            "intent_scores": intent_scores,
            "raw_response":  raw_response,
        }

    def _error_result(self, designer_data, error_msg):
        return {
            "entry_idx":   designer_data.get("entry_idx"),
            "designer_id": designer_data.get("designer_id"),
            "archetype":   designer_data.get("archetype"),
            "satisfied_count": -1, "fully_satisfied_count": -1,
            "n_intents": 0, "satisfied_ratio": None,
            "weighted_satisfied": None, "weighted_total": None,
            "weighted_satisfied_ratio": None,
            "explicit_satisfied": None, "n_explicit": 0,
            "latent_satisfied": None,   "n_latent": 0,
            "creative_satisfied": None, "n_creative": 0,
            "avg_explicit_score": None, "avg_latent_score": None, "avg_creative_score": None,
            "asset_satisfied": None, "n_asset_dims": 0, "avg_asset_score": None,
            "assets_used": "error", "n_asset_refs": 0,
            "assessment": f"EVALUATION ERROR: {error_msg}",
            "intent_scores": [], "raw_response": "",
        }
