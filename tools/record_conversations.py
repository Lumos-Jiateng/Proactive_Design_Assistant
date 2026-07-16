#!/usr/bin/env python3
"""
record_conversations.py
-----------------------
Generates a self-contained HTML conversation report for a single
pipeline + PCT + case combination, with inline released-dim annotations
inserted after each designer_response checkpoint turn.

Usage:
    python3 tools/record_conversations.py \
        --pipeline text_only_crystallization \
        --pct 10 \
        --case 1 \
        --out Visualization/conversations/conv_text_only_crystallization_pct10_case001.html
"""

import argparse
import html
import json
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _text(content) -> str:
    """Flatten content: string or list-of-dicts -> plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(item.get("text", item.get("content", "")))
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p)
    return str(content)


def _load_json(path: Path):
    """Load JSON from path, return None if missing."""
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _get_step(turn: dict) -> str:
    """Returns 'step' or 'label' field, whichever is present."""
    return turn.get("step") or turn.get("label") or ""


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_checkpoints(case_dir: Path) -> dict:
    """
    Returns { 'K1': data_or_None, 'K3': data_or_None, 'K5': data_or_None }
    Skips any checkpoint directory that does not exist.
    """
    result = {}
    for k in (1, 3, 5):
        cp_path = case_dir / f"checkpoint_K{k}" / "released_dims.json"
        result[f"K{k}"] = _load_json(cp_path)
    return result


def build_incremental_dims(checkpoints: dict, explicit_names: set) -> dict:
    """
    Returns { 'K1': set, 'K3': set, 'K5': set } of newly-released dim names
    per checkpoint.
      K1 new = K1 names - explicit_names   (explicit are auto-released at start)
      K3 new = K3 names - K1 names
      K5 new = K5 names - K3 names
    Missing checkpoints produce empty sets.
    """
    def names(data) -> set:
        if data is None:
            return set()
        return set(data.get("released_dim_names", []))

    k1_names = names(checkpoints.get("K1"))
    k3_names = names(checkpoints.get("K3"))
    k5_names = names(checkpoints.get("K5"))

    return {
        "K1": k1_names - explicit_names,
        "K3": k3_names - k1_names,
        "K5": k5_names - k3_names,
    }


def find_checkpoint_turn_indices(turns: list) -> dict:
    """
    Map checkpoint name -> 0-based index of the corresponding user_response
    turn with step=="designer_response".
      K1 = 1st such turn, K3 = 3rd, K5 = 5th.
    Returns { 'K1': idx_or_None, 'K3': idx_or_None, 'K5': idx_or_None }
    """
    designer_response_count = 0
    mapping: dict = {"K1": None, "K3": None, "K5": None}
    target_rounds = {1: "K1", 3: "K3", 5: "K5"}

    for i, turn in enumerate(turns):
        if (
            turn.get("role") == "user_response"
            and _get_step(turn) == "designer_response"
        ):
            designer_response_count += 1
            key = target_rounds.get(designer_response_count)
            if key:
                mapping[key] = i

    return mapping


# ---------------------------------------------------------------------------
# HTML rendering helpers
# ---------------------------------------------------------------------------

ROLE_META = {
    "user_prompt_system":  ("SYSTEM",       "badge-system"),
    "user_prompt_input":   ("USER INPUT",   "badge-user-input"),
    "user_response":       ("USER",         "badge-user"),
    "agent_prompt_system": ("SYSTEM",       "badge-system"),
    "agent_response":      ("AGENT",        "badge-agent"),
    "image_output":        ("IMAGE PROMPT", "badge-image"),
}

STEP_LABELS = {
    "initial_brief":        "Initial Brief",
    "crystallize_system":   "Crystallization System",
    "design_status":        "Design Status",
    "designer_response":    "Designer Response",
    "image_prompt":         "Image Prompt",
    # clarification pipeline labels
    "clarify_system":       "Clarification System",
    "clarify_questions":    "Clarification Questions",
    "clarify_answer":       "Clarification Answer",
}


def _role_badge(role: str) -> tuple:
    return ROLE_META.get(role, (role.upper().replace("_", " "), "badge-system"))


def _step_label(step: str) -> str:
    if not step:
        return ""
    return STEP_LABELS.get(step, step.replace("_", " ").title())


def _esc(text: str) -> str:
    return html.escape(str(text))


def _render_dim_pill(name: str, new: bool) -> str:
    cls = "dim-pill-new" if new else "dim-pill-old"
    return f'<span class="{cls}">{_esc(name)}</span>'


def _render_checkpoint_annotation(
    cp_name: str,
    cp_data: dict,
    new_names: set,
) -> str:
    """Render the inline checkpoint annotation box after a designer_response turn."""
    if cp_data is None:
        return ""

    all_names_at_cp = set(cp_data.get("released_dim_names", []))
    new_count = len(new_names)

    # Running totals from the checkpoint data
    lc_pct = cp_data.get("latent_exploration", 0) * 100
    cc_pct = cp_data.get("creative_exploration", 0) * 100
    released_total   = cp_data.get("released_total", 0)
    released_latent  = cp_data.get("released_latent", 0)
    released_creative = cp_data.get("released_creative", 0)
    n_latent  = cp_data.get("n_latent", 0)
    n_creative = cp_data.get("n_creative", 0)

    # Build pills: new dims (green) first, then already-released (grey)
    pills_html = ""
    for name in sorted(new_names):
        pills_html += _render_dim_pill(name, True) + "\n"
    already_names = all_names_at_cp - new_names
    for name in sorted(already_names):
        pills_html += _render_dim_pill(name, False) + "\n"

    return f"""
<div class="checkpoint-annotation">
  <div class="checkpoint-header">
    <span class="checkpoint-badge">CHECKPOINT {_esc(cp_name)}</span>
    <span class="checkpoint-stats">
      +{new_count} new dims this checkpoint &nbsp;&middot;&nbsp;
      Total released: {released_total}
      &nbsp;({released_latent}/{n_latent} latent, {released_creative}/{n_creative} creative)
    </span>
  </div>
  <div class="checkpoint-rates">
    <span class="rate-label">Latent coverage:</span>
    <span class="rate-value">{lc_pct:.1f}%</span>
    &nbsp;&nbsp;&nbsp;
    <span class="rate-label">Creative coverage:</span>
    <span class="rate-value">{cc_pct:.1f}%</span>
  </div>
  <div class="dim-pills">
    {pills_html.strip()}
  </div>
</div>
"""


def _render_turn(turn_idx: int, turn: dict, annotation_html: str = "") -> str:
    """Render a single conversation turn as an HTML block."""
    role = turn.get("role", "unknown")
    step = _get_step(turn)
    content_raw = _text(turn.get("content", ""))
    image_path = turn.get("image_path", "")

    badge_text, badge_cls = _role_badge(role)
    step_str = _step_label(step)
    round_num = turn.get("round", "")
    round_str = f" &middot; Round {round_num}" if round_num else ""

    turn_id = f"turn-{turn_idx}"

    # Truncation: show first 800 chars with toggle
    TRUNCATE_AT = 800
    content_esc = _esc(content_raw)
    if len(content_raw) > TRUNCATE_AT:
        short_esc = _esc(content_raw[:TRUNCATE_AT])
        full_section = (
            f'<span class="content-short" id="{turn_id}-short">'
            f'{short_esc}'
            f'<span class="ellipsis">…</span> '
            f'<button class="toggle-btn" onclick="toggleContent(\'{turn_id}\')">show more</button>'
            f'</span>'
            f'<span class="content-full" id="{turn_id}-full" style="display:none">'
            f'{content_esc}'
            f' <button class="toggle-btn" onclick="toggleContent(\'{turn_id}\')">show less</button>'
            f'</span>'
        )
    else:
        full_section = (
            f'<span class="content-full" id="{turn_id}-full">{content_esc}</span>'
        )

    image_note = ""
    if image_path:
        fname = os.path.basename(image_path)
        image_note = f'<div class="image-note">&#128247; Image file: {_esc(fname)}</div>'

    return (
        f'<div class="turn turn-role-{_esc(role.replace("_", "-"))}" id="{turn_id}">\n'
        f'  <div class="turn-header">\n'
        f'    <span class="badge {badge_cls}">{_esc(badge_text)}</span>\n'
        f'    <span class="turn-step">{_esc(step_str)}{round_str}</span>\n'
        f'    <span class="turn-index" title="turn index">#{turn_idx}</span>\n'
        f'  </div>\n'
        f'  <div class="turn-content">{full_section}{image_note}</div>\n'
        f'{annotation_html}'
        f'</div>\n'
    )


def _render_final_summary(final_data: dict) -> str:
    """Render the bottom summary table of all released dims."""
    if not final_data:
        return ""

    names = sorted(final_data.get("released_dim_names", []))
    released_total    = final_data.get("released_total", 0)
    total_intents     = final_data.get("total_intents", 0)
    released_latent   = final_data.get("released_latent", 0)
    n_latent          = final_data.get("n_latent", 0)
    released_creative = final_data.get("released_creative", 0)
    n_creative        = final_data.get("n_creative", 0)
    released_explicit = final_data.get("released_explicit", 0)
    n_explicit        = final_data.get("n_explicit", 0)
    lc  = final_data.get("latent_exploration", 0) * 100
    cc  = final_data.get("creative_exploration", 0) * 100
    exp_pct = (released_explicit / max(n_explicit, 1)) * 100
    overall = final_data.get("exploration_ratio", released_total / max(total_intents, 1)) * 100

    pills_html = "\n".join(_render_dim_pill(n, True) for n in names)

    return (
        f'<div class="final-summary">\n'
        f'  <h2>Final Released Dimensions</h2>\n'
        f'  <table class="summary-table">\n'
        f'    <thead><tr>'
        f'<th>Tier</th><th>Released</th><th>Total</th><th>Coverage</th>'
        f'</tr></thead>\n'
        f'    <tbody>\n'
        f'      <tr><td>Explicit</td><td>{released_explicit}</td>'
        f'<td>{n_explicit}</td><td>{exp_pct:.1f}%</td></tr>\n'
        f'      <tr><td>Latent</td><td>{released_latent}</td>'
        f'<td>{n_latent}</td><td>{lc:.1f}%</td></tr>\n'
        f'      <tr><td>Creative</td><td>{released_creative}</td>'
        f'<td>{n_creative}</td><td>{cc:.1f}%</td></tr>\n'
        f'      <tr class="summary-total">'
        f'<td><strong>Total</strong></td>'
        f'<td><strong>{released_total}</strong></td>'
        f'<td><strong>{total_intents}</strong></td>'
        f'<td><strong>{overall:.1f}%</strong></td></tr>\n'
        f'    </tbody>\n'
        f'  </table>\n'
        f'  <div class="dim-pills final-pills">\n{pills_html}\n  </div>\n'
        f'</div>\n'
    )


# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------

CSS = """\
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
               "Helvetica Neue", Arial, sans-serif;
  font-size: 14px;
  line-height: 1.65;
  background: #f0f2f5;
  color: #1a1a2e;
}

/* ---- Nav header ---- */
.nav-header {
  background: #1a1a2e;
  color: #e8eaf6;
  padding: 14px 24px;
  position: sticky;
  top: 0;
  z-index: 100;
  box-shadow: 0 2px 10px rgba(0,0,0,0.45);
}
.nav-header h1 {
  font-size: 17px;
  font-weight: 600;
  letter-spacing: 0.2px;
}
.nav-header .meta {
  display: flex;
  flex-wrap: wrap;
  gap: 0 20px;
  font-size: 12px;
  color: #9fa8da;
  margin-top: 5px;
}
.nav-header .meta strong { color: #c5cae9; }

/* ---- Page container ---- */
.container {
  max-width: 900px;
  margin: 0 auto;
  padding: 24px 16px 72px;
}

/* ---- Turn blocks ---- */
.turn {
  background: #ffffff;
  border-radius: 8px;
  margin-bottom: 14px;
  box-shadow: 0 1px 4px rgba(0,0,0,0.07);
  overflow: hidden;
}

.turn-header {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 9px 14px;
  background: #f8f9fb;
  border-bottom: 1px solid #ebebeb;
}

.badge {
  display: inline-block;
  padding: 2px 10px;
  border-radius: 10px;
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.7px;
  text-transform: uppercase;
  white-space: nowrap;
}
.badge-system      { background: #e0e0e0; color: #5a5a5a; }
.badge-agent       { background: #bbdefb; color: #1565c0; }
.badge-user        { background: #c8e6c9; color: #256029; }
.badge-user-input  { background: #dcedc8; color: #33691e; }
.badge-image       { background: #ffe0b2; color: #bf360c; }

.turn-step {
  font-size: 12px;
  color: #888;
  font-style: italic;
}

.turn-index {
  margin-left: auto;
  font-size: 11px;
  color: #bbb;
}

.turn-content {
  padding: 13px 16px;
  white-space: pre-wrap;
  word-break: break-word;
  font-size: 13px;
  color: #2c2c3e;
  line-height: 1.75;
}

.image-note {
  margin-top: 10px;
  padding: 6px 12px;
  background: #fff8e1;
  border-left: 3px solid #ffca28;
  font-size: 12px;
  color: #6d4c41;
  border-radius: 0 4px 4px 0;
}

/* show more / show less */
.toggle-btn {
  display: inline-block;
  margin-left: 8px;
  padding: 1px 9px;
  font-size: 11px;
  color: #1565c0;
  background: none;
  border: 1px solid #90caf9;
  border-radius: 10px;
  cursor: pointer;
  vertical-align: middle;
  transition: background 0.15s;
}
.toggle-btn:hover { background: #e3f2fd; }
.ellipsis { color: #bbb; }

/* ---- Checkpoint annotation ---- */
.checkpoint-annotation {
  margin: 0 14px 14px;
  padding: 13px 15px;
  background: #fffde7;
  border-left: 4px solid #f9a825;
  border-radius: 0 6px 6px 0;
}

.checkpoint-header {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
  margin-bottom: 5px;
}

.checkpoint-badge {
  font-size: 10.5px;
  font-weight: 800;
  letter-spacing: 0.8px;
  text-transform: uppercase;
  background: #f9a825;
  color: #fff;
  padding: 2px 10px;
  border-radius: 10px;
  white-space: nowrap;
}

.checkpoint-stats {
  font-size: 12px;
  color: #5d4037;
}

.checkpoint-rates {
  margin-bottom: 9px;
  font-size: 12px;
  color: #6d4c41;
}
.rate-label { font-weight: 600; }
.rate-value { color: #2e7d32; font-weight: 700; }

/* ---- Dim pills ---- */
.dim-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  margin-top: 8px;
}

.dim-pill-new {
  display: inline-block;
  padding: 3px 10px;
  background: #e8f5e9;
  border: 1px solid #a5d6a7;
  color: #2e7d32;
  font-size: 11.5px;
  border-radius: 12px;
  font-weight: 500;
}

.dim-pill-old {
  display: inline-block;
  padding: 3px 10px;
  background: #f5f5f5;
  border: 1px solid #e0e0e0;
  color: #777;
  font-size: 11.5px;
  border-radius: 12px;
}

/* ---- Final summary ---- */
.final-summary {
  background: #fff;
  border-radius: 8px;
  padding: 24px;
  box-shadow: 0 1px 4px rgba(0,0,0,0.07);
  margin-top: 36px;
}

.final-summary h2 {
  font-size: 15px;
  font-weight: 700;
  margin-bottom: 16px;
  color: #1a1a2e;
  text-transform: uppercase;
  letter-spacing: 0.5px;
}

.summary-table {
  width: 100%;
  border-collapse: collapse;
  margin-bottom: 20px;
  font-size: 13px;
}
.summary-table th {
  background: #1a1a2e;
  color: #e8eaf6;
  padding: 8px 14px;
  text-align: left;
  font-weight: 600;
}
.summary-table td {
  padding: 8px 14px;
  border-bottom: 1px solid #f0f0f0;
}
.summary-table tr:nth-child(even) td { background: #fafafa; }
.summary-total td {
  background: #e8eaf6 !important;
  border-top: 2px solid #9fa8da;
}

.final-pills { margin-top: 6px; }

/* ---- Responsive ---- */
@media (max-width: 600px) {
  .nav-header .meta { flex-direction: column; gap: 2px; }
  .checkpoint-header { flex-direction: column; align-items: flex-start; }
}
"""

# ---------------------------------------------------------------------------
# JavaScript
# ---------------------------------------------------------------------------

JS = """\
function toggleContent(turnId) {
  var shortEl = document.getElementById(turnId + '-short');
  var fullEl  = document.getElementById(turnId + '-full');
  if (!fullEl) return;
  if (fullEl.style.display === 'none') {
    if (shortEl) shortEl.style.display = 'none';
    fullEl.style.display = '';
  } else {
    fullEl.style.display = 'none';
    if (shortEl) shortEl.style.display = '';
  }
}
"""


# ---------------------------------------------------------------------------
# Main report builder
# ---------------------------------------------------------------------------

def build_report(
    pipeline: str,
    pct: int,
    case_idx: int,
    case_dir: Path,
) -> str:
    """Build and return a complete self-contained HTML string for the given case."""

    # --- Load conversation ---
    conv_path = case_dir / "conversation.json"
    if not conv_path.exists():
        sys.exit(f"ERROR: conversation.json not found at {conv_path}")
    with open(conv_path) as f:
        turns = json.load(f)

    # --- Meta ---
    meta = _load_json(case_dir / "meta.json") or {}
    archetype        = meta.get("archetype", "")
    designer_summary = meta.get("designer_summary", "")

    # --- Final released dims ---
    final_data = _load_json(case_dir / "released_dims.json") or {}

    # --- Checkpoints ---
    checkpoints = load_checkpoints(case_dir)  # {K1/K3/K5: data_or_None}

    # --- Derive explicit dim names ---
    # Priority: intent_selections.json label_layer starting with "explicit"
    explicit_names: set = set()
    intent_sel = _load_json(case_dir / "intent_selections.json")
    if intent_sel:
        for entry in intent_sel:
            ll = entry.get("label_layer", "")
            if ll.startswith("explicit"):
                dim = entry.get("dimension", "").strip()
                if dim:
                    explicit_names.add(dim)

    # Fallback: if intent_selections not available, use names present in K1
    # that we cannot attribute to latent/creative (conservative: leave as empty set
    # so K1 shows all newly seen dims rather than zero).
    # Actually a cleaner fallback: dims that appear at every checkpoint and in final
    # (always released) are likely explicit. Use n_explicit count as guard.
    if not explicit_names and final_data:
        n_exp = final_data.get("n_explicit", 0)
        # Heuristic: if K1 exists, the first n_exp dims alphabetically that appear
        # in K1 are probably explicit. This is imprecise but safe to skip; leaving
        # explicit_names empty means K1 shows all released dims as "new" which is
        # acceptable for visualization purposes.
        pass

    # --- Incremental new dims per checkpoint ---
    new_dims = build_incremental_dims(checkpoints, explicit_names)

    # --- Map checkpoint name -> turn index ---
    cp_turn_map = find_checkpoint_turn_indices(turns)

    # Invert: turn_index -> list of checkpoint names
    turn_cp_map: dict = {}
    for cp_name, idx in cp_turn_map.items():
        if idx is not None:
            turn_cp_map.setdefault(idx, []).append(cp_name)

    # --- Render turns ---
    turns_html = ""
    for i, turn in enumerate(turns):
        annotation = ""
        for cp_name in turn_cp_map.get(i, []):
            cp_data = checkpoints.get(cp_name)
            if cp_data is not None:
                annotation += _render_checkpoint_annotation(
                    cp_name=cp_name,
                    cp_data=cp_data,
                    new_names=new_dims.get(cp_name, set()),
                )
        turns_html += _render_turn(i, turn, annotation)

    summary_html = _render_final_summary(final_data)

    # --- Nav header meta ---
    case_str = f"case_{case_idx:03d}"
    nav_parts = [
        f'<span>Pipeline: <strong>{_esc(pipeline)}</strong></span>',
        f'<span>PCT: <strong>{pct}%</strong></span>',
        f'<span>Case: <strong>{_esc(case_str)}</strong></span>',
    ]
    if archetype:
        nav_parts.append(f'<span>Archetype: <strong>{_esc(archetype)}</strong></span>')
    if designer_summary:
        nav_parts.append(
            f'<span style="color:#7986cb;font-style:italic">{_esc(designer_summary)}</span>'
        )
    nav_meta = "\n    ".join(nav_parts)

    # --- Assemble full HTML document ---
    doc = (
        '<!DOCTYPE html>\n'
        '<html lang="en">\n'
        '<head>\n'
        '  <meta charset="UTF-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0">\n'
        f'  <title>Conversation: {_esc(pipeline)} | PCT={pct}% | {_esc(case_str)}</title>\n'
        '  <style>\n' + CSS + '\n  </style>\n'
        '</head>\n'
        '<body>\n\n'
        '<div class="nav-header">\n'
        '  <h1>Proactive Design Assistant &mdash; Conversation Report</h1>\n'
        '  <div class="meta">\n'
        f'    {nav_meta}\n'
        '  </div>\n'
        '</div>\n\n'
        '<div class="container">\n'
        + turns_html
        + '\n'
        + summary_html
        + '</div>\n\n'
        '<script>\n' + JS + '\n</script>\n'
        '</body>\n'
        '</html>\n'
    )
    return doc


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate a self-contained HTML conversation report with inline "
            "released-dim annotations at checkpoint turns."
        )
    )
    parser.add_argument(
        "--pipeline", required=True,
        help="Pipeline name, e.g. agent_ours_text"
    )
    parser.add_argument(
        "--pct", required=True, type=int,
        help="Explicit-intent PCT level, e.g. 10 or 30"
    )
    parser.add_argument(
        "--case", default=1, type=int,
        help="Case index (1-based, default: 1)"
    )
    parser.add_argument(
        "--out", default=None,
        help=(
            "Output HTML file path. "
            "Defaults to Visualization/conversations/conv_{pipeline}_pct{pct}_case{case:03d}.html "
            "relative to the project root."
        ),
    )
    parser.add_argument(
        "--results-root", default=None,
        help="Path to the Results/ directory. Auto-detected from script location if omitted.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Resolve project root (parent of this script's directory)
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    # Resolve Results root
    if args.results_root:
        results_root = Path(args.results_root).resolve()
    else:
        results_root = project_root / "Results"
        if not results_root.exists():
            # Try CWD-relative fallback
            results_root = Path("Results").resolve()

    # Resolve case directory
    case_str = f"case_{args.case:03d}"
    case_dir = results_root / f"{args.pct}_explicit" / args.pipeline / case_str

    if not case_dir.exists():
        sys.exit(
            f"ERROR: Case directory not found:\n  {case_dir}\n"
            f"  Results root searched: {results_root}\n"
            f"  Pipeline={args.pipeline}  PCT={args.pct}  Case={case_str}"
        )

    # Resolve output path
    if args.out:
        out_path = Path(args.out).resolve()
    else:
        out_dir = project_root / "Visualization" / "conversations"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"conv_{args.pipeline}_pct{args.pct}_{case_str}.html"

    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"  Case dir : {case_dir}")
    report_html = build_report(
        pipeline=args.pipeline,
        pct=args.pct,
        case_idx=args.case,
        case_dir=case_dir,
    )

    out_path.write_text(report_html, encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024
    print(f"  Written  : {out_path}  ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
