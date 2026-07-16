#!/usr/bin/env bash
# record_all.sh
# -------------
# Generate conversation HTML reports for every available pipeline × PCT × case
# found under Results/.
#
# Output layout:
#   Visualization/conversations/{pct_explicit}/{pipeline}/case_{NNN}.html
#
# A master index (Visualization/conversations/index.html) is also written.
#
# Usage:
#   bash tools/record_all.sh               # all found conversations
#   bash tools/record_all.sh --pct 10 30   # restrict to specific PCT levels
#   bash tools/record_all.sh --pipeline agent_ours_text agent_ours_multi
#   bash tools/record_all.sh --case 0 1 2  # restrict to specific case indices

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
PYTHON="${PYTHON:-python3}"
RECORD_SCRIPT="$SCRIPT_DIR/record_conversations.py"
RESULTS_ROOT="$PROJECT_ROOT/Results"
OUT_ROOT="$PROJECT_ROOT/Visualization/conversations"

# ── argument parsing ────────────────────────────────────────────────────────
FILTER_PCTS=()
FILTER_PIPES=()
FILTER_CASES=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pct)
      shift
      while [[ $# -gt 0 && "$1" != --* ]]; do FILTER_PCTS+=("$1"); shift; done ;;
    --pipeline)
      shift
      while [[ $# -gt 0 && "$1" != --* ]]; do FILTER_PIPES+=("$1"); shift; done ;;
    --case)
      shift
      while [[ $# -gt 0 && "$1" != --* ]]; do FILTER_CASES+=("$1"); shift; done ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

# ── helpers ──────────────────────────────────────────────────────────────────
contains() {   # contains needle "${array[@]}"
  local needle="$1"; shift
  for item in "$@"; do [[ "$item" == "$needle" ]] && return 0; done
  return 1
}

# ── discover what exists ─────────────────────────────────────────────────────
# Collect (pct, pipeline, case_idx) triples from Results/ directory tree
declare -a JOBS_PCT JOBS_PIPE JOBS_CASE

for pct_dir in "$RESULTS_ROOT"/*/; do
  pct_label="$(basename "$pct_dir")"           # e.g. 10_explicit
  pct_num="${pct_label%%_*}"                   # e.g. 10

  [[ ${#FILTER_PCTS[@]} -gt 0 ]] && ! contains "$pct_num" "${FILTER_PCTS[@]}" && continue

  for pipe_dir in "$pct_dir"*/; do
    pipe="$(basename "$pipe_dir")"
    [[ "$pipe" == "eval" ]] && continue

    [[ ${#FILTER_PIPES[@]} -gt 0 ]] && ! contains "$pipe" "${FILTER_PIPES[@]}" && continue

    for case_dir in "$pipe_dir"case_*/; do
      [[ -f "$case_dir/conversation.json" ]] || continue
      case_name="$(basename "$case_dir")"      # e.g. case_003
      case_idx="${case_name##case_0*}"         # strip "case_0" prefix
      # Handle case_000 → 0, case_001 → 1, etc
      case_idx=$(echo "$case_name" | sed 's/case_0*//' | sed 's/^$/0/')

      [[ ${#FILTER_CASES[@]} -gt 0 ]] && ! contains "$case_idx" "${FILTER_CASES[@]}" && continue

      JOBS_PCT+=("$pct_num")
      JOBS_PIPE+=("$pipe")
      JOBS_CASE+=("$case_idx")
    done
  done
done

TOTAL="${#JOBS_PCT[@]}"
if [[ $TOTAL -eq 0 ]]; then
  echo "No conversations found under $RESULTS_ROOT" >&2; exit 1
fi

echo "Generating $TOTAL conversation HTML reports …"
echo "Output root: $OUT_ROOT"
echo ""

# ── generate HTML files ───────────────────────────────────────────────────────
COUNT=0
FAILED=0
GENERATED_FILES=()

for (( i=0; i<TOTAL; i++ )); do
  pct="${JOBS_PCT[$i]}"
  pipe="${JOBS_PIPE[$i]}"
  case_idx="${JOBS_CASE[$i]}"
  case_str="$(printf 'case_%03d' "$case_idx")"

  out_dir="$OUT_ROOT/${pct}_explicit/$pipe"
  mkdir -p "$out_dir"
  out_file="$out_dir/${case_str}.html"

  COUNT=$(( COUNT + 1 ))
  printf "[%3d/%3d] %s/%s/%s … " "$COUNT" "$TOTAL" "${pct}_explicit" "$pipe" "$case_str"

  OUTPUT=$("$PYTHON" "$RECORD_SCRIPT" \
      --pipeline "$pipe" \
      --pct "$pct" \
      --case "$case_idx" \
      --out "$out_file" \
      --results-root "$RESULTS_ROOT" 2>&1) && STATUS=0 || STATUS=$?

  if [[ $STATUS -eq 0 ]]; then
    SIZE=$(du -h "$out_file" 2>/dev/null | cut -f1)
    echo "ok  ($SIZE)"
    GENERATED_FILES+=("$pct|$pipe|$case_idx|$out_file")
  else
    echo "FAILED"
    echo "$OUTPUT" | sed 's/^/    /' >&2
    FAILED=$(( FAILED + 1 ))
  fi
done

# ── generate master index HTML ────────────────────────────────────────────────
INDEX_FILE="$OUT_ROOT/index.html"

"$PYTHON" - <<PYEOF
import json, os
from pathlib import Path

out_root = Path("$OUT_ROOT")
results_root = Path("$RESULTS_ROOT")

# Collect all generated HTML files with metadata
entries = []
for pct_dir in sorted(out_root.iterdir()):
    if not pct_dir.is_dir() or pct_dir.name == "index.html":
        continue
    pct_num = pct_dir.name.replace("_explicit", "")
    for pipe_dir in sorted(pct_dir.iterdir()):
        if not pipe_dir.is_dir():
            continue
        pipe = pipe_dir.name
        for html_file in sorted(pipe_dir.glob("case_*.html")):
            case_str = html_file.stem  # case_000
            case_idx = int(case_str.split("_")[1])
            # Try to get archetype from meta.json
            meta_path = results_root / f"{pct_num}_explicit" / pipe / case_str / "meta.json"
            archetype = ""
            if meta_path.exists():
                try:
                    with open(meta_path) as f:
                        meta = json.load(f)
                    archetype = meta.get("archetype", "")
                except:
                    pass
            # Try to get lc/cc from released_dims.json
            rd_path = results_root / f"{pct_num}_explicit" / pipe / case_str / "released_dims.json"
            lc, cc = None, None
            if rd_path.exists():
                try:
                    with open(rd_path) as f:
                        rd = json.load(f)
                    lc = rd.get("latent_exploration", 0) * 100
                    cc = rd.get("creative_exploration", 0) * 100
                except:
                    pass
            rel_path = html_file.relative_to(out_root)
            entries.append({
                "pct": pct_num, "pipe": pipe, "case": case_str,
                "case_idx": case_idx, "archetype": archetype,
                "lc": lc, "cc": cc, "rel_path": str(rel_path),
            })

# Group by pct → pipeline
from collections import defaultdict
by_pct = defaultdict(lambda: defaultdict(list))
for e in entries:
    by_pct[e["pct"]][e["pipe"]].append(e)

PIPE_ORDER = [
    "single_round", "clarification", "multi_clarification",
    "feedback_caption", "feedback_image",
    "clarification_multi_feedback",
    "agent_ours", "agent_ours_text", "agent_ours_multi",
]

PCT_ORDER = ["10", "30", "50", "70"]

ARCHETYPES = {
    0: "The Minimalist",
    1: "The Narrative Builder",
    2: "The Systematic Strategist",
    3: "The Aesthetic Purist",
    4: "The Bold Experimenter",
}

def lc_color(v):
    if v is None: return "#eee"
    g = int(v * 2); r = 255 - g
    return f"rgb({r},{min(g,200)},120)"

body = ""
for pct in PCT_ORDER:
    if pct not in by_pct:
        continue
    n_explicit = {"10": 5, "30": 15, "50": 25, "70": 35}.get(pct, "?")
    body += f'''
<div class="pct-block">
  <h2>PCT = {pct}% &nbsp;<small>({n_explicit} explicit dims in brief)</small></h2>
'''
    pct_pipes = by_pct[pct]
    for pipe in PIPE_ORDER:
        if pipe not in pct_pipes:
            continue
        cases = sorted(pct_pipes[pipe], key=lambda x: x["case_idx"])
        body += f'  <div class="pipe-block"><h3>{pipe}</h3><div class="case-grid">\n'
        for e in cases:
            arch = e["archetype"] or ARCHETYPES.get(e["case_idx"], "")
            lc_str = f"{e['lc']:.0f}%" if e["lc"] is not None else "—"
            cc_str = f"{e['cc']:.0f}%" if e["cc"] is not None else "—"
            lc_bg = lc_color(e["lc"])
            body += f'''    <a class="case-card" href="{e['rel_path']}" target="_blank">
      <div class="card-case">{e["case"]}</div>
      <div class="card-arch">{arch}</div>
      <div class="card-stats">
        <span style="background:{lc_bg}" class="stat-pill">lc {lc_str}</span>
        <span class="stat-pill cc-pill">cc {cc_str}</span>
      </div>
    </a>\n'''
        body += '  </div></div>\n'
    body += '</div>\n'

total = len(entries)
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PDA Conversation Index</title>
<style>
*,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
  font-size:14px;line-height:1.6;background:#f0f2f5;color:#1a1a2e}}
.header{{background:#1a1a2e;color:#e8eaf6;padding:18px 28px;position:sticky;top:0;z-index:100;
  box-shadow:0 2px 10px rgba(0,0,0,.45)}}
.header h1{{font-size:18px;font-weight:700}}
.header p{{font-size:12px;color:#9fa8da;margin-top:4px}}
.container{{max-width:1200px;margin:0 auto;padding:28px 16px 80px}}
.pct-block{{background:#fff;border-radius:10px;padding:22px 24px;margin-bottom:28px;
  box-shadow:0 1px 6px rgba(0,0,0,.07)}}
.pct-block h2{{font-size:15px;font-weight:700;text-transform:uppercase;letter-spacing:.5px;
  color:#1a1a2e;margin-bottom:16px}}
.pct-block h2 small{{font-size:12px;font-weight:400;text-transform:none;color:#888}}
.pipe-block{{margin-bottom:18px}}
.pipe-block h3{{font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:.6px;
  color:#607d8b;margin-bottom:8px;padding-bottom:5px;border-bottom:1px solid #eceff1}}
.case-grid{{display:flex;flex-wrap:wrap;gap:10px}}
.case-card{{display:block;width:170px;padding:10px 12px;background:#f8f9fb;
  border:1px solid #e0e0e0;border-radius:8px;text-decoration:none;color:#1a1a2e;
  transition:box-shadow .15s,border-color .15s}}
.case-card:hover{{box-shadow:0 3px 10px rgba(0,0,0,.12);border-color:#90caf9}}
.card-case{{font-size:11px;font-weight:700;color:#555;letter-spacing:.4px;text-transform:uppercase}}
.card-arch{{font-size:12px;color:#2c3e50;margin-top:2px;white-space:nowrap;overflow:hidden;
  text-overflow:ellipsis}}
.card-stats{{display:flex;gap:5px;margin-top:7px;flex-wrap:wrap}}
.stat-pill{{font-size:11px;font-weight:600;padding:2px 8px;border-radius:9px;color:#fff}}
.cc-pill{{background:#7986cb}}
</style>
</head>
<body>
<div class="header">
  <h1>Proactive Design Assistant — Conversation Index</h1>
  <p>{total} conversation records &nbsp;·&nbsp; 4 PCT levels × 9 pipelines × 5 cases
     &nbsp;·&nbsp; Click any card to open the annotated conversation</p>
</div>
<div class="container">
{body}
</div>
</body>
</html>"""

out = Path("$OUT_ROOT") / "index.html"
out.write_text(html, encoding="utf-8")
print(f"Index written: {out}  ({len(html)//1024} KB, {total} entries)")
PYEOF

echo ""
echo "Done: $((TOTAL - FAILED))/$TOTAL succeeded."
[[ $FAILED -gt 0 ]] && echo "WARNING: $FAILED report(s) failed." && exit 1
echo "Master index: $OUT_ROOT/index.html"
