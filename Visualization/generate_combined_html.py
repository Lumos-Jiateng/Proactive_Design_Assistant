#!/usr/bin/env python3
"""
Combine per-explicit% HTML reports (from generate_results_html.py) into a
single self-contained file with a top-level tab per explicit% split.

Usage:
  python Visualization/generate_combined_html.py \
      --pct 10 30 50 70 --case 3 \
      --out Visualization/results_allpct_case003.html
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Visualization"))

import generate_results_html as g


def render_pct_block(pct: int, case_idx: int, pipelines: list[str]) -> str:
    """Render one explicit% split's summary + all pipeline sections, with
    every internal anchor id namespaced by pct so multiple splits can share
    one page without id collisions."""
    results_dir = ROOT / "Results" / f"{pct}_explicit"
    print(f"=== {pct}% explicit ===")

    summary_html = g.render_summary_table(results_dir, pipelines)
    summary_html = summary_html.replace('id="summary"', f'id="summary-{pct}"')

    nav_links = (
        f'<span class="nav-label">{pct}% jump to:</span>'
        f'<a href="#summary-{pct}">Summary</a>'
    )
    sections_html = ""
    for pipe_key in pipelines:
        print(f"  Rendering {pipe_key}…")
        section = g.render_pipeline_section(pipe_key, results_dir)
        section = section.replace(f'id="pipe-{pipe_key}"', f'id="pipe-{pct}-{pipe_key}"')
        sections_html += section
        nav_links += f'<a href="#pipe-{pct}-{pipe_key}">{g.escape(g.PIPELINE_LABELS.get(pipe_key, pipe_key))}</a>'

    return f"""
<div class="pct-block" data-pct="{pct}" style="display:none">
  <nav class="nav">{nav_links}</nav>
  <div class="page">
    {summary_html}
    {sections_html}
  </div>
</div>"""


def generate(pcts: list[int], case_idx: int, out_path: Path, pipelines=None):
    pipelines = pipelines or g.PIPELINES

    tab_buttons = "".join(
        f'<button class="pct-tab" data-pct="{pct}" onclick="showPct({pct})">{pct}% explicit</button>'
        for pct in pcts
    )

    blocks_html = ""
    for pct in pcts:
        blocks_html += render_pct_block(pct, case_idx, pipelines)

    print(f"  Encoding {len(g._IMG_REGISTRY)} unique images across all splits…")
    img_store = g.build_img_store()

    tab_css = """
.pct-tabs{position:sticky;top:0;z-index:100;background:#1a1a2e;padding:10px 16px;
  display:flex;gap:8px;box-shadow:0 2px 6px rgba(0,0,0,.3)}
.pct-tab{background:#2d2d44;color:#eee;border:1px solid #444;border-radius:6px;
  padding:8px 18px;cursor:pointer;font-size:14px;font-weight:600}
.pct-tab.active{background:#4a7fd6;border-color:#4a7fd6}
"""
    tab_js = f"""
function showPct(pct) {{
  document.querySelectorAll('.pct-block').forEach(function(el) {{
    el.style.display = (el.dataset.pct == pct) ? 'block' : 'none';
  }});
  document.querySelectorAll('.pct-tab').forEach(function(btn) {{
    btn.classList.toggle('active', btn.dataset.pct == pct);
  }});
}}
showPct({pcts[0]});
"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Proactive Design Assistant — Results (case_{case_idx:03d}, all explicit% splits)</title>
<style>{g.CSS}{tab_css}</style>
</head>
<body>
<div class="pct-tabs">{tab_buttons}</div>
{blocks_html}
{img_store}
<script>{g.JS}</script>
<script>{tab_js}</script>
</body>
</html>"""

    out_path.write_text(html, encoding="utf-8")
    size_mb = out_path.stat().st_size / 1e6
    print(f"Written → {out_path}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pct", nargs="*", type=int, default=[10, 30, 50, 70])
    parser.add_argument("--case", type=int, default=3)
    parser.add_argument("--out", default="Visualization/results_allpct_case003.html")
    parser.add_argument("--pipelines", nargs="*", default=None, choices=g.PIPELINES)
    args = parser.parse_args()

    out_path = (ROOT / args.out).resolve()
    generate(args.pct, args.case, out_path, pipelines=args.pipelines)
