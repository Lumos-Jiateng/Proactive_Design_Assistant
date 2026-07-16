#!/usr/bin/env python3
"""
Generate a self-contained HTML report from run_testing_eval results.

Usage:
  python Visualization/generate_results_html.py \
      --results Results/10_explicit \
      --out Visualization/results_10pct.html
"""
from __future__ import annotations
import argparse
import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PIPELINES = [
    "no_interaction",
    "text_only_caption",
    "text_only_clarification",
    "text_only_crystallization",
    "image_only",
    "text_and_image_caption",
    "text_and_image_clarification",
    "text_and_image_crystallization",
]

PIPELINE_LABELS = {
    "no_interaction":                "No Interaction",
    "text_only_caption":             "Text-Only · Caption",
    "text_only_clarification":       "Text-Only · Clarification",
    "text_only_crystallization":     "Text-Only · Crystallization",
    "image_only":                    "Image-Only",
    "text_and_image_caption":        "Text+Image · Caption",
    "text_and_image_clarification":  "Text+Image · Clarification",
    "text_and_image_crystallization":"Text+Image · Crystallization ★",
}

# Role display config: (display_name, css_class, collapsible)
ROLE_CONFIG = {
    "user_prompt_system":               ("User System Prompt",       "role-sys",       True),
    "user_prompt_input":                ("User Input Context",        "role-sys",       True),
    "user_stage_response":              ("User Draft (Initial)",      "role-draft",     True),
    "user_response":                    ("User → Agent",              "role-user",      False),
    "user_prompt_system__reflect":      ("Reflect · System",          "role-sys",       True),
    "user_prompt_input__reflect":       ("Reflect · Input",           "role-sys",       True),
    "user_stage_response__reflect":     ("Reflect · Output",          "role-reflect",   True),
    "user_prompt_system__articulate":   ("Articulate · System",       "role-sys",       True),
    "user_prompt_input__articulate":    ("Articulate · Input",        "role-sys",       True),
    "user_stage_response__articulate":  ("Articulate · Output",       "role-articulate",True),
    "agent_prompt_system":              ("Agent System Prompt",       "role-sys",       True),
    "agent_prompt_system__crystallize": ("Agent Crystallize Prompt",  "role-sys",       True),
    "agent_prompt_system__generate":    ("Agent Generate Prompt",     "role-sys",       True),
    "agent_prompt_system__memory":      ("Memory Update Prompt",      "role-sys",       True),
    "agent_response":                   ("Agent → Designer",          "role-agent",     False),
    "agent_response__memory":           ("🧠 Co-designer Memory",     "role-memory",    False),
    "image_output":                     ("",                          "role-image",     False),
}

# Global image registry: resolved_path -> img_id
_IMG_REGISTRY: dict[str, str] = {}


def _register_img(path: str | Path) -> str | None:
    """Register image, return its HTML id (or None if missing)."""
    p = Path(path)
    if not p.exists():
        return None
    key = str(p.resolve())
    if key not in _IMG_REGISTRY:
        img_id = f"img{len(_IMG_REGISTRY)}"
        _IMG_REGISTRY[key] = img_id
    return _IMG_REGISTRY[key]


def _build_img_tag(img_id: str, alt: str = "", extra_class: str = "") -> str:
    cls = f' class="{extra_class}"' if extra_class else ""
    return f'<img data-iid="{img_id}"{cls} alt="{escape(alt)}">'


def escape(s: str) -> str:
    return (str(s)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;"))


def render_asset_paths_note(turn: dict) -> str:
    """Small note listing any reference asset images attached to this turn
    (dimension + file path) -- shown as a path marker, not the image itself,
    since these are the designer's own reference assets, not generated output."""
    asset_paths = turn.get("asset_paths")
    if not asset_paths:
        return ""
    items = "".join(
        f'<div>📎 {escape(a.get("dimension", "?"))}: <code>{escape(a.get("path", "?"))}</code></div>'
        for a in asset_paths
    )
    return f'<div class="asset-path-note">{items}</div>'


def render_turn(turn: dict, idx: int) -> str:
    role        = turn.get("role", "unknown")
    label       = turn.get("label", "")
    round_n     = turn.get("round", "")
    content     = turn.get("content", "")
    image_path  = turn.get("image_path")
    asset_note  = render_asset_paths_note(turn)

    # Normalize role key for lookup
    lookup = role
    if role == "agent_prompt_system":
        if "memory" in label:
            lookup = "agent_prompt_system__memory"
        elif "crystallize" in label:
            lookup = "agent_prompt_system__crystallize"
        elif "generate" in label or "render" in label:
            lookup = "agent_prompt_system__generate"
    elif role == "agent_response" and "memory" in label:
        lookup = "agent_response__memory"

    display_name, css_class, collapsible = ROLE_CONFIG.get(
        lookup, (role, "role-unknown", False)
    )

    round_badge = (f'<span class="round-badge">Round {round_n}</span>'
                   if round_n else "")

    # ── image_output ──────────────────────────────────────────────────────────
    if role == "image_output":
        parts = []
        if label == "presentation_image" and content:
            parts.append(
                f'<div class="presentation-text">{escape(str(content))}</div>'
            )
        if image_path:
            img_id = _register_img(image_path)
            fname = Path(image_path).name
            if label == "round_image":
                img_label = f"Round {round_n} Output"
            elif "anchor" in fname:
                img_label = "Anchor Image"
            else:
                img_label = "Generated Image"
            if img_id:
                parts.append(
                    f'<div class="img-wrapper">'
                    f'  <div class="img-label">{img_label} — {escape(fname)}</div>'
                    f'  {_build_img_tag(img_id, fname)}'
                    f'</div>'
                )
            else:
                parts.append(
                    f'<div class="missing-img">Image not found: '
                    f'{escape(str(image_path))}</div>'
                )
        if not parts:
            return ""
        lbl = "Presentation Image" if label == "presentation_image" else "Round Image"
        return (
            f'<div class="turn {css_class}" data-idx="{idx}">'
            f'  <div class="turn-header">'
            f'    <span class="turn-role">{escape(lbl)}</span>{round_badge}'
            f'  </div>'
            f'  <div class="turn-body">{"".join(parts)}</div>'
            f'</div>'
        )

    # ── text turns ────────────────────────────────────────────────────────────
    if isinstance(content, list):
        content_str = "\n".join(
            p.get("text", "") for p in content if p.get("type") == "text"
        )
    else:
        content_str = str(content)

    uid = f"t{idx}"
    if collapsible:
        collapse_btn = (
            f'<button class="collapse-btn" data-target="{uid}">▶ show</button>'
        )
        body_cls = "turn-body collapsed"
    else:
        collapse_btn = ""
        body_cls = "turn-body"

    round_sfx  = f"  [{round_n}]" if round_n else ""
    label_span = (f" · <span class='turn-label'>{escape(label)}</span>"
                  if label else "")

    header = (
        f'<div class="turn-header">'
        f'  <span class="turn-role">{escape(display_name)}{round_sfx}</span>'
        f'  {label_span}{round_badge}{collapse_btn}'
        f'</div>'
    )
    body = (
        f'<div class="{body_cls}" id="{uid}">'
        f'  <pre class="turn-content">{escape(content_str)}</pre>'
        f'  {asset_note}'
        f'</div>'
    )
    return f'<div class="turn {css_class}" data-idx="{idx}">{header}{body}</div>'


def load_eval(results_dir: Path, pipe_key: str, k: int | None) -> dict:
    if k is None:
        p = results_dir / "eval" / pipe_key / "eval_summary.json"
    else:
        p = results_dir / "eval" / pipe_key / f"K{k}" / "eval_summary.json"
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            pass
    return {}


def score_bar(val, color: str = "#4a9eff") -> str:
    try:
        pct = min(100, max(0, float(val)))
    except (TypeError, ValueError):
        pct = 0
    return (
        f'<div class="score-bar-wrap">'
        f'  <div class="score-bar" style="width:{pct:.0f}%;background:{color}"></div>'
        f'  <span class="score-val">{val}</span>'
        f'</div>'
    )


def render_eval_card(eval_data: dict, k_label: str) -> str:
    vl  = eval_data.get("vlm_scores", {})
    cv  = eval_data.get("coverage", {})
    ef  = eval_data.get("efficiency", {})
    ic  = eval_data.get("intent_counts", {})
    tb  = eval_data.get("token_burden", {})
    rv  = eval_data.get("intent_revisions", {})

    w    = vl.get("w_score", "—")
    ex   = vl.get("explicit_sat_pct", "—")
    la   = vl.get("latent_sat_pct", "—")
    cr   = vl.get("creative_sat_pct", "—")
    avg_ex = vl.get("avg_explicit_score", "—")
    avg_la = vl.get("avg_latent_score", "—")
    avg_cr = vl.get("avg_creative_score", "—")
    cov       = cv.get("total_coverage_pct", "—")
    cov_exp   = cv.get("explicit_coverage_pct", "—")
    cov_lat   = cv.get("latent_coverage_pct", "—")
    cov_cre   = cv.get("creative_coverage_pct", "—")
    gen  = ef.get("total_generated", 0)
    tpd  = ef.get("tokens_per_discovery", None)
    disc = ef.get("n_discovered_latent_creative", 0)
    tpd_str = str(tpd) if tpd is not None else "∞"
    n_ex = ic.get("explicit", "?")
    n_la = ic.get("latent", "?")
    n_cr = ic.get("creative", "?")

    presentation_perceived = tb.get("presentation_perceived_tokens", "—")

    n_rev       = rv.get("n_revisions", 0)
    n_blocked   = rv.get("n_blocked_revisions", 0)
    n_unapplied = rv.get("n_unapplied_revisions", 0)
    rev_sat_pct = rv.get("revision_satisfied_pct", None)
    rev_sat_str = f"{rev_sat_pct}%" if rev_sat_pct is not None else "—"

    return f"""
<div class="eval-card">
  <div class="eval-card-title">Checkpoint {k_label}</div>
  <table class="eval-table">
    <tr><th>Metric</th><th>Value</th><th>Bar</th></tr>
    <tr class="highlight">
      <td>w_score <span class="meta">(VLM judge, raw &lt;3 floored to 0, equal-weight)</span></td>
      <td>{w}</td><td>{score_bar(w, "#2563eb")}</td>
    </tr>
    <tr>
      <td>Explicit <span class="meta">({n_ex} dims)</span></td>
      <td>{ex}% <span class="meta">({avg_ex}/5)</span></td><td>{score_bar(ex, "#16a34a")}</td>
    </tr>
    <tr>
      <td>Latent <span class="meta">({n_la} dims)</span></td>
      <td>{la}% <span class="meta">({avg_la}/5)</span></td><td>{score_bar(la, "#d97706")}</td>
    </tr>
    <tr>
      <td>Creative <span class="meta">({n_cr} dims)</span></td>
      <td>{cr}% <span class="meta">({avg_cr}/5)</span></td><td>{score_bar(cr, "#7c3aed")}</td>
    </tr>
    <tr><td colspan="3" class="sep"></td></tr>
    <tr><td colspan="3" class="subhead">Coverage <span class="meta">(rule-based: communicated to agent)</span></td></tr>
    <tr>
      <td>Total</td>
      <td>{cov}%</td><td>{score_bar(cov, "#0891b2")}</td>
    </tr>
    <tr><td>Explicit</td><td colspan="2">{cov_exp}%</td></tr>
    <tr><td>Latent</td><td colspan="2">{cov_lat}%</td></tr>
    <tr><td>Creative</td><td colspan="2">{cov_cre}%</td></tr>
    <tr><td colspan="3" class="sep"></td></tr>
    <tr><td colspan="3" class="subhead">Preference changes executed</td></tr>
    <tr><td>Applied</td><td colspan="2"><strong>{n_rev}</strong></td></tr>
    <tr><td>Blocked <span class="meta">(asset-immutable)</span></td><td colspan="2">{n_blocked}</td></tr>
    <tr><td>Unapplied <span class="meta">(matched, not live)</span></td><td colspan="2">{n_unapplied}</td></tr>
    <tr><td>Applied revisions satisfied</td><td colspan="2">{rev_sat_str}</td></tr>
    <tr><td colspan="3" class="sep"></td></tr>
    <tr><td>User tokens generated</td><td colspan="2">{gen}</td></tr>
    <tr><td>Perception tokens <span class="meta">(presentation only)</span></td><td colspan="2">{presentation_perceived}</td></tr>
    <tr><td>Dims discovered (lat+cre)</td><td colspan="2">{disc}</td></tr>
    <tr><td>Tokens / discovery</td><td colspan="2"><strong>{tpd_str}</strong></td></tr>
  </table>
</div>"""


def render_pipeline_section(pipe_key: str, results_dir: Path) -> str:
    label    = PIPELINE_LABELS.get(pipe_key, pipe_key)
    case_dir = results_dir / pipe_key / "case_003"
    conv_path = case_dir / "conversation.json"
    is_multi = pipe_key != "no_interaction"
    ks       = [1, 3] if is_multi else []

    # Eval cards
    eval_html = '<div class="eval-cards">'
    if not is_multi:
        eval_html += render_eval_card(load_eval(results_dir, pipe_key, None), "final")
    else:
        for k in ks:
            eval_html += render_eval_card(load_eval(results_dir, pipe_key, k), f"K{k}")
    eval_html += "</div>"

    # Checkpoint / final images
    ck_html = '<div class="checkpoint-imgs">'
    img_paths = []
    if ks:
        for k in ks:
            img_p = case_dir / f"checkpoint_K{k}" / "final_image.png"
            if img_p.exists():
                img_paths.append((f"K={k} Final", img_p))
    else:
        img_p = case_dir / "final_image.png"
        if img_p.exists():
            img_paths.append(("Final Image", img_p))

    for lbl, img_p in img_paths:
        img_id = _register_img(img_p)
        if img_id:
            ck_html += (
                f'<div class="ck-img-wrap">'
                f'  <div class="ck-label">{escape(lbl)}</div>'
                f'  {_build_img_tag(img_id, lbl, "ck-img")}'
                f'</div>'
            )
    ck_html += "</div>"

    # Conversation
    turns_html = ""
    if conv_path.exists():
        try:
            turns = json.loads(conv_path.read_text())
            turns_html = "".join(render_turn(t, i) for i, t in enumerate(turns))
        except Exception as e:
            turns_html = f'<div class="error">Failed to load conversation: {escape(str(e))}</div>'
    else:
        turns_html = '<div class="missing">conversation.json not found</div>'

    return f"""
<div class="pipeline-section" id="pipe-{pipe_key}">
  <h2 class="pipeline-title">{escape(label)}</h2>
  <div class="section-grid">
    <div class="left-col">
      {eval_html}
      {ck_html}
    </div>
    <div class="right-col">
      <h3 class="conv-title">Conversation History</h3>
      <div class="conversation">{turns_html}</div>
    </div>
  </div>
</div>"""


def render_asset_breakdown_table(data: dict, display_order: list[str]) -> str:
    """One row per asset-tagged (reference-image) dimension, one column per
    pipeline/checkpoint -- the per-dimension detail behind the pooled
    asset% column in the summary table above. Cell = coverage-gated score
    (0-5); dimmed + marked "uncovered" if the dimension was never
    communicated to the agent this run (so its score is forced to 0
    regardless of what the raw VLM judgment said)."""
    dim_names: list[str] = []
    seen = set()
    per_key_dims: dict[str, dict[str, dict]] = {}
    for key in display_order:
        per_dim = data.get(key, {}).get("asset_scores", {}).get("per_dimension", [])
        per_key_dims[key] = {d["dimension"]: d for d in per_dim}
        for d in per_dim:
            if d["dimension"] not in seen:
                seen.add(d["dimension"])
                dim_names.append(d["dimension"])

    if not dim_names:
        return ""

    header_cells = "".join(f"<th>{escape(key)}</th>" for key in display_order)
    rows = ""
    for dim in dim_names:
        cells = ""
        for key in display_order:
            entry = per_key_dims[key].get(dim)
            if entry is None:
                cells += "<td class='num'>—</td>"
                continue
            covered = entry.get("covered", True)
            cls = "num" + ("" if covered else " uncovered-cell")
            title = "not communicated to the agent this run" if not covered else escape(entry.get("explanation", ""))
            cells += f"<td class='{cls}' title=\"{title}\">{entry['score']}</td>"
        rows += f"<tr><td>{escape(dim)}</td>{cells}</tr>"

    return f"""
<div class="asset-breakdown-section">
  <h3>Per-Dimension Asset Satisfaction (reference-image dims)</h3>
  <table class="summary-table asset-breakdown-table">
    <thead><tr><th>Dimension</th>{header_cells}</tr></thead>
    <tbody>{rows}</tbody>
  </table>
  <p class="note">Score 0-5, coverage-gated (0 if never communicated to the agent this run) &nbsp;·&nbsp;
  dimmed cells = dimension was never communicated to the agent, so its score is forced to 0 regardless of the raw VLM judgment</p>
</div>"""


def render_summary_table(results_dir: Path, pipelines: list[str]) -> str:
    all_sum = results_dir / "eval" / "all_pipelines_summary.json"
    if not all_sum.exists():
        return "<p>all_pipelines_summary.json not found</p>"
    data = json.loads(all_sum.read_text())

    display_order = []
    for p in pipelines:
        if p == "no_interaction":
            display_order.append(p)
        else:
            display_order.append(f"{p}/K1")
            display_order.append(f"{p}/K3")

    rows = ""
    for key in display_order:
        s   = data.get(key, {})
        vl  = s.get("vlm_scores", {})
        cv  = s.get("coverage", {})
        ef  = s.get("efficiency", {})
        w   = vl.get("w_score", "—")
        ex  = vl.get("explicit_sat_pct", "—")
        la  = vl.get("latent_sat_pct", "—")
        cr  = vl.get("creative_sat_pct", "—")
        cov     = cv.get("total_coverage_pct", "—")
        cov_lat = cv.get("latent_coverage_pct", "—")
        cov_cre = cv.get("creative_coverage_pct", "—")
        asset_sat = s.get("asset_scores", {}).get("asset_sat_pct", "—")
        gen = ef.get("total_generated", "—")
        tpd = ef.get("tokens_per_discovery", None)
        tpd_str = str(tpd) if tpd is not None else "∞"
        rv  = s.get("intent_revisions", {})
        if rv:
            n_rev     = rv.get("n_revisions", 0)
            n_blocked = rv.get("n_blocked_revisions", 0)
            n_unappl  = rv.get("n_unapplied_revisions", 0)
            rev_str = f'<strong>{n_rev} applied</strong>'
            extras = []
            if n_blocked:
                extras.append(f'{n_blocked} blocked (asset-immutable)')
            if n_unappl:
                extras.append(f'{n_unappl} unapplied')
            if extras:
                rev_str += f' <span class="meta">({", ".join(extras)})</span>'
        else:
            rev_str = "—"
        perc_tok = s.get("token_burden", {}).get("presentation_perceived_tokens", "—")
        tr_class = " class='ours-row'" if "crystallization" in key else ""
        pipe_anchor = key.split("/")[0]
        rows += (
            f"<tr{tr_class}>"
            f"<td><a href='#pipe-{pipe_anchor}'>{escape(key)}</a></td>"
            f"<td class='num bold'>{w}</td>"
            f"<td class='num'>{ex}</td>"
            f"<td class='num'>{la}</td>"
            f"<td class='num'>{cr}</td>"
            f"<td class='num'>{cov}</td>"
            f"<td class='num'>{cov_lat}</td>"
            f"<td class='num'>{cov_cre}</td>"
            f"<td class='num'>{asset_sat}</td>"
            f"<td class='num'>{rev_str}</td>"
            f"<td class='num'>{gen}</td>"
            f"<td class='num'>{perc_tok}</td>"
            f"<td class='num'>{tpd_str}</td>"
            f"</tr>"
        )

    return f"""
<div class="summary-section" id="summary">
  <h2>Results Summary — 10% Explicit · Case 003 (The Classical Traditionalist)</h2>
  <table class="summary-table">
    <thead>
      <tr>
        <th>Pipeline / K</th><th>w_score</th><th>exp%</th><th>lat%</th>
        <th>cre%</th><th>cov%</th><th>cov-lat%</th><th>cov-cre%</th><th>asset%</th>
        <th>revisions</th><th>gen tok</th><th>perc tok</th><th>tok/disc</th>
      </tr>
    </thead>
    <tbody>{rows}</tbody>
  </table>
  <p class="note">★ = our main contribution &nbsp;·&nbsp;
  Raw VLM score used as-is for covered dims; a dim never communicated to the agent scores 0 outright, then averaged over ALL dims in that tier (percentage = avg/5*100) &nbsp;·&nbsp;
  w_score pools explicit+latent+creative with equal weight (no per-tier multiplier) &nbsp;·&nbsp;
  asset% = same rule applied only to asset-tagged (reference-image) dims — see per-dimension breakdown below &nbsp;·&nbsp;
  cov% = rule-based: dims actually communicated to the agent (total / latent / creative) &nbsp;·&nbsp;
  revisions = preference changes actually applied mid-interaction &nbsp;·&nbsp;
  perc tok = perception tokens from the agent's presentation only (excludes re-reads) &nbsp;·&nbsp;
  tok/disc = user tokens per latent/creative discovery (lower is better)</p>
</div>
{render_asset_breakdown_table(data, display_order)}"""


# ── HTML shell ─────────────────────────────────────────────────────────────────

CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
  background:#0f1117;color:#e2e8f0;font-size:14px;line-height:1.5}
a{color:#60a5fa;text-decoration:none}a:hover{text-decoration:underline}

.nav{position:sticky;top:0;z-index:100;background:#1e2130;
  border-bottom:1px solid #2d3548;padding:8px 20px;
  display:flex;gap:6px;flex-wrap:wrap;align-items:center}
.nav-label{color:#94a3b8;font-size:12px;margin-right:4px}
.nav a{padding:4px 10px;border-radius:4px;background:#2d3548;
  color:#cbd5e1;font-size:12px}
.nav a:hover{background:#3b82f6;color:#fff;text-decoration:none}

.page{max-width:1600px;margin:0 auto;padding:24px 20px}

.asset-breakdown-section{margin:16px 0 32px}
.asset-breakdown-table{font-size:12px}
.asset-breakdown-table th, .asset-breakdown-table td{padding:4px 8px}
.uncovered-cell{color:#64748b;background:#1a1f2e}

.summary-section{margin-bottom:48px}
.summary-section h2{font-size:18px;color:#f1f5f9;margin-bottom:16px}
.summary-table{width:100%;border-collapse:collapse;font-size:13px}
.summary-table th{background:#1e2130;color:#94a3b8;padding:8px 12px;
  text-align:left;border-bottom:2px solid #2d3548}
.summary-table td{padding:7px 12px;border-bottom:1px solid #1e2130}
.summary-table tr:hover td{background:#1a1f2e}
.ours-row td{background:#1a2040}.ours-row:hover td{background:#1e2550}
.num{text-align:right;font-variant-numeric:tabular-nums}
.bold{font-weight:700;color:#93c5fd}
.note{font-size:12px;color:#64748b;margin-top:8px}

.pipeline-section{margin-bottom:64px;scroll-margin-top:60px}
.pipeline-title{font-size:20px;color:#f8fafc;padding-bottom:8px;
  border-bottom:2px solid #3b82f6;margin-bottom:20px}
.section-grid{display:grid;grid-template-columns:400px 1fr;gap:24px}
@media(max-width:900px){.section-grid{grid-template-columns:1fr}}

.eval-cards{display:flex;flex-direction:column;gap:16px;margin-bottom:20px}
.eval-card{background:#1e2130;border-radius:8px;padding:16px;
  border:1px solid #2d3548}
.eval-card-title{font-weight:700;color:#93c5fd;margin-bottom:10px;font-size:14px}
.eval-table{width:100%;border-collapse:collapse;font-size:13px}
.eval-table th{color:#64748b;text-align:left;padding:4px 6px;font-size:11px}
.eval-table td{padding:4px 6px;vertical-align:middle}
.eval-table tr.highlight td{background:#1a2040}
.eval-table .meta{color:#64748b;font-size:11px}
.eval-table .sep td{height:8px}
.eval-table .subhead{color:#93c5fd;font-size:11px;font-weight:700;
  text-transform:uppercase;letter-spacing:.03em;padding-top:6px}
.score-bar-wrap{display:flex;align-items:center;gap:6px;min-width:100px}
.score-bar{height:8px;border-radius:4px;opacity:.8}
.score-val{font-size:11px;color:#94a3b8;white-space:nowrap}

.checkpoint-imgs{display:flex;flex-wrap:wrap;gap:12px}
.ck-img-wrap{flex:1;min-width:160px}
.ck-label{font-size:11px;color:#64748b;margin-bottom:4px}
img.ck-img{width:100%;border-radius:4px;border:1px solid #2d3548}

.conv-title{font-size:14px;color:#94a3b8;margin-bottom:12px;
  border-bottom:1px solid #2d3548;padding-bottom:6px}
.conversation{display:flex;flex-direction:column;gap:6px}

.turn{border-radius:6px;overflow:hidden;border:1px solid #2d3548}
.turn-header{display:flex;align-items:center;gap:8px;padding:6px 10px;font-size:12px}
.turn-role{font-weight:600}
.turn-label{color:#64748b;font-style:italic}
.round-badge{background:#1e3a5f;color:#93c5fd;padding:1px 6px;
  border-radius:10px;font-size:11px;margin-left:auto}
.collapse-btn{margin-left:auto;background:#2d3548;color:#94a3b8;
  border:none;border-radius:4px;padding:2px 8px;font-size:11px;cursor:pointer}
.collapse-btn:hover{background:#3b82f6;color:#fff}
.turn-body{padding:8px 12px}
.turn-body.collapsed{display:none}
.turn-content{white-space:pre-wrap;word-break:break-word;font-size:12px;
  font-family:'SF Mono','Fira Code',monospace;color:#cbd5e1}

.role-sys .turn-header{background:#1a1f2e;color:#64748b}
.role-sys .turn-role{color:#64748b}
.role-user .turn-header{background:#1a3a1a}
.role-user .turn-role{color:#4ade80}
.role-user .turn-body{background:#0f1f0f}
.role-user .turn-content{color:#86efac}
.role-agent .turn-header{background:#1a2550}
.role-agent .turn-role{color:#60a5fa}
.role-agent .turn-body{background:#0f1630}
.role-agent .turn-content{color:#bfdbfe}
.role-draft .turn-header{background:#1f1a0f}
.role-draft .turn-role{color:#fbbf24}
.role-reflect .turn-header{background:#1a1030}
.role-reflect .turn-role{color:#a78bfa}
.role-articulate .turn-header{background:#1a1030}
.role-articulate .turn-role{color:#c4b5fd}
.role-memory .turn-header{background:#0f2418}
.role-memory .turn-role{color:#4ade80}
.role-memory .turn-body{background:#0a1810}
.role-memory .turn-content{color:#86efac}
.role-image .turn-header{background:#1a1a2a;color:#94a3b8}
.role-image .turn-role{color:#94a3b8}
.role-image .turn-body{background:#111;padding:12px}
.role-unknown .turn-header{background:#2d2d2d;color:#888}

.img-wrapper{margin-top:8px}
.img-label{font-size:11px;color:#64748b;margin-bottom:4px}
.img-wrapper img{max-width:100%;border-radius:4px;border:1px solid #2d3548}
.presentation-text{font-size:12px;color:#94a3b8;white-space:pre-wrap;
  font-family:'SF Mono',monospace;margin-bottom:8px;max-height:200px;
  overflow-y:auto;background:#0f1117;padding:8px;border-radius:4px;
  border:1px solid #2d3548}
.missing-img{color:#f87171;font-size:12px;padding:4px}
.asset-path-note{margin-top:6px;font-size:11px;color:#94a3b8}
.asset-path-note code{color:#fbbf24;background:#1a1f2e;padding:1px 4px;border-radius:3px}
.missing,.error{color:#f87171;padding:12px}
#img-store{display:none}
"""

JS = r"""
document.addEventListener('DOMContentLoaded', () => {
  // Collapse toggle
  document.querySelectorAll('.collapse-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const header = btn.closest('.turn-header');
      const body   = header && header.nextElementSibling;
      if (!body) return;
      const collapsed = body.classList.toggle('collapsed');
      btn.textContent = collapsed ? '▶ show' : '▼ hide';
    });
  });

  // Fill lazy image src from hidden store
  const store = document.getElementById('img-store');
  if (store) {
    const map = {};
    store.querySelectorAll('img[id]').forEach(el => { map[el.id] = el.src; });
    document.querySelectorAll('img[data-iid]').forEach(el => {
      const src = map[el.dataset.iid];
      if (src) el.src = src;
    });
  }
});
"""


def build_img_store() -> str:
    """Hidden div containing one <img> per unique path, keyed by id."""
    parts = ['<div id="img-store">']
    for path, img_id in _IMG_REGISTRY.items():
        data = Path(path).read_bytes()
        b64  = base64.b64encode(data).decode()
        parts.append(f'<img id="{img_id}" src="data:image/png;base64,{b64}">')
    parts.append("</div>")
    return "\n".join(parts)


def generate(results_dir: Path, out_path: Path, pipelines: list[str] | None = None):
    pipelines = pipelines or PIPELINES
    print(f"Loading results from {results_dir}…")
    print(f"  Pipelines: {', '.join(pipelines)}")

    summary_html = render_summary_table(results_dir, pipelines)

    nav_links = '<span class="nav-label">Jump to:</span><a href="#summary">Summary</a>'
    for p in pipelines:
        nav_links += (
            f'<a href="#pipe-{p}">{escape(PIPELINE_LABELS.get(p, p))}</a>'
        )

    sections_html = ""
    for pipe_key in pipelines:
        print(f"  Rendering {pipe_key}…")
        sections_html += render_pipeline_section(pipe_key, results_dir)

    # Build image store after all sections (registry now complete)
    print(f"  Encoding {len(_IMG_REGISTRY)} unique images…")
    img_store = build_img_store()

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Proactive Design Assistant — Results (10% Explicit)</title>
<style>{CSS}</style>
</head>
<body>
<nav class="nav">{nav_links}</nav>
<div class="page">
  {summary_html}
  {sections_html}
</div>
{img_store}
<script>{JS}</script>
</body>
</html>"""

    out_path.write_text(html, encoding="utf-8")
    size_mb = out_path.stat().st_size / 1e6
    print(f"Written → {out_path}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="Results/10_explicit")
    parser.add_argument("--out", default="Visualization/results_10pct.html")
    parser.add_argument("--pipelines", nargs="*", default=None, choices=PIPELINES,
                        help="Subset of pipeline keys to render (default: all 8)")
    args = parser.parse_args()

    results_dir = (ROOT / args.results).resolve()
    out_path    = (ROOT / args.out).resolve()

    if not results_dir.exists():
        print(f"ERROR: results dir not found: {results_dir}", file=sys.stderr)
        sys.exit(1)

    generate(results_dir, out_path, pipelines=args.pipelines)
