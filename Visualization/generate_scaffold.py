"""generate_scaffold.py

Produces Visualization/scaffold.html — a static audit document showing the
full conversation scaffold for all 8 design agents.

For each agent:
  - System prompts are extracted verbatim from the agent .py source files via regex.
  - All other turns are rendered as styled placeholders.
  - One full K=1 cycle is shown per multi-round agent.

Run:
    python3 Visualization/generate_scaffold.py
"""

import re
import html
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

_PRESENTATIONS_DIR = ROOT / "Agent_Baseline/presentations"

# Multiple pipeline keys can point at the same file now -- each presentation
# module holds ONE set of prompt constants shared by its text_only /
# text_and_image variants (they differ only in whether an image is rendered
# and shown, not in their prompt text).
AGENT_FILES = {
    "no_interaction":                 _PRESENTATIONS_DIR / "no_interaction.py",
    "text_only_caption":              _PRESENTATIONS_DIR / "iterative_generation.py",
    "text_only_clarification":        _PRESENTATIONS_DIR / "clarification.py",
    "text_only_crystallization":      _PRESENTATIONS_DIR / "crystallization.py",
    "image_only":                     _PRESENTATIONS_DIR / "iterative_generation.py",
    "text_and_image_caption":         _PRESENTATIONS_DIR / "iterative_generation.py",
    "text_and_image_clarification":   _PRESENTATIONS_DIR / "clarification.py",
    "text_and_image_crystallization": _PRESENTATIONS_DIR / "crystallization.py",
}

# ---------------------------------------------------------------------------
# Extract string constants from a Python source file
# Matches: _VAR_NAME = """..."""  or  _VAR_NAME = """\..."""
# ---------------------------------------------------------------------------

def extract_string_constants(path: Path) -> dict[str, str]:
    """Return {variable_name: string_value} for all _XXX = \"\"\"...\"\"\" blocks."""
    source = path.read_text(encoding="utf-8")
    # Match triple-quoted strings assigned to _UPPERCASE names
    pattern = re.compile(
        r'^(_[A-Z][A-Z0-9_]*)\s*=\s*"""(.*?)"""',
        re.DOTALL | re.MULTILINE,
    )
    return {m.group(1): m.group(2) for m in pattern.finditer(source)}


# ---------------------------------------------------------------------------
# Load all constants for each agent file
# ---------------------------------------------------------------------------

constants: dict[str, dict[str, str]] = {}
for key, path in AGENT_FILES.items():
    constants[key] = extract_string_constants(path)

# ---------------------------------------------------------------------------
# Build scaffold turn lists
# Each turn is a dict with keys:
#   type        : SYSTEM | USER | AGENT | IMAGE | CHECKPOINT | DESIGNER
#   label       : human-readable label
#   content     : actual text (for SYSTEM) or None (for placeholder turns)
#   placeholder : placeholder text (for non-SYSTEM turns)
#   method_note : optional annotation about which user_agent method is called
# ---------------------------------------------------------------------------

def sys_turn(label: str, content: str) -> dict:
    return {"type": "SYSTEM", "label": label, "content": content,
            "placeholder": None, "method_note": None}

def user_turn(label: str, placeholder: str, method_note: str = None) -> dict:
    return {"type": "USER", "label": label, "content": None,
            "placeholder": placeholder, "method_note": method_note}

def agent_turn(label: str, placeholder: str) -> dict:
    return {"type": "AGENT", "label": label, "content": None,
            "placeholder": placeholder, "method_note": None}

def image_turn(label: str, placeholder: str) -> dict:
    return {"type": "IMAGE", "label": label, "content": None,
            "placeholder": placeholder, "method_note": None}

def checkpoint_turn(label: str, placeholder: str) -> dict:
    return {"type": "CHECKPOINT", "label": label, "content": None,
            "placeholder": placeholder, "method_note": None}

def designer_turn(label: str, placeholder: str, method_note: str = None) -> dict:
    return {"type": "DESIGNER", "label": label, "content": None,
            "placeholder": placeholder, "method_note": method_note}


# ---------------------------------------------------------------------------
# 1. no_interaction
# ---------------------------------------------------------------------------
def scaffold_no_interaction() -> list[dict]:
    c = constants["no_interaction"]
    turns = [
        user_turn(
            "Initial Brief",
            "[ Designer submits initial brief — image-prompt-ready text (+ optional reference asset images) ]",
        ),
    ]
    # Asset integration is conditional; show it as an optional system step
    if "_ASSET_INTEGRATE_SYSTEM" in c:
        turns.append(sys_turn(
            "Asset Integration System (conditional — only when reference assets are present)",
            c["_ASSET_INTEGRATE_SYSTEM"],
        ))
        turns.append(agent_turn(
            "Asset-Integrated Image Prompt",
            "[ Agent weaves asset visual descriptions into the brief to produce an image prompt ]",
        ))
    turns += [
        image_turn(
            "Final Image Rendered",
            "[ Image rendered from the prompt — shown to designer as final output ]",
        ),
    ]
    return turns


# ---------------------------------------------------------------------------
# 2. text_only_caption  (feedback_mode="caption")
# ---------------------------------------------------------------------------
def scaffold_text_only_caption() -> list[dict]:
    c = constants["text_only_caption"]
    turns = [
        sys_turn("Agent System Prompt", c["_AGENT_SYSTEM"]),
        user_turn(
            "Initial Brief",
            "[ Designer submits initial brief ]",
        ),
        # ---- Round 1 ----
        agent_turn(
            "Round 1 — Agent Acknowledgement + Image Prompt (caption)",
            "[ Agent acknowledges brief and outputs 'Updated design prompt: ...' ]",
        ),
        image_turn(
            "Round 1 — Image Rendered (NOT shown to designer)",
            "[ Image rendered from the caption prompt — for evaluation only, NOT shown to designer ]",
        ),
        designer_turn(
            "Round 1 — Designer Feedback (text only, no image)",
            "[ Designer provides revision request based on the caption text only (no image seen) ]",
            method_note=(
                "Calls: respond_to_presentation(user_guide, text=image_prompt, image_path=None)  "
                "— designer reads caption text only; no rendered image is passed."
            ),
        ),
        # ---- Checkpoint K=1 ----
        checkpoint_turn(
            "Checkpoint K=1 — Image After 1 Feedback Turn",
            "[ Agent generates updated image prompt; image rendered and saved for evaluation — designer does not see it ]",
        ),
    ]
    return turns


# ---------------------------------------------------------------------------
# 3. text_only_clarification
# ---------------------------------------------------------------------------
def scaffold_text_only_clarification() -> list[dict]:
    c = constants["text_only_clarification"]
    turns = [
        user_turn(
            "Initial Brief",
            "[ Designer submits initial brief ]",
        ),
        # ---- Round 1 ----
        sys_turn("Round 1 — Clarification System Prompt", c["_ROUND1_SYSTEM"]),
        agent_turn(
            "Round 1 — Clarification Questions (3–4 questions)",
            "[ Agent asks 3–4 targeted questions about unspecified design dimensions ]",
        ),
        designer_turn(
            "Round 1 — Designer Answers (text only, no image)",
            "[ Designer answers the clarification questions; no image has been shown ]",
            method_note=(
                "Calls: respond_to_presentation(user_guide, text=clar_qs, image_path=None)  "
                "— designer answers text Q&A only; no image shown at any point during clarification."
            ),
        ),
        # ---- Checkpoint K=1 ----
        sys_turn("Checkpoint K=1 — Generate System Prompt", c["_GENERATE_SYSTEM"]),
        checkpoint_turn(
            "Checkpoint K=1 — Image Prompt Generated",
            "[ Agent synthesises all answers into an image-generation prompt ]",
        ),
        image_turn(
            "Checkpoint K=1 — Image Rendered (NOT shown to designer)",
            "[ Image rendered from synthesised prompt — for evaluation only, NOT shown to designer ]",
        ),
    ]
    return turns


# ---------------------------------------------------------------------------
# 4. text_only_crystallization
# ---------------------------------------------------------------------------
def scaffold_text_only_crystallization() -> list[dict]:
    c = constants["text_only_crystallization"]
    turns = [
        user_turn(
            "Initial Brief",
            "[ Designer submits initial brief ]",
        ),
        # ---- Round 1 ----
        sys_turn("Round 1 — Initial Crystallize System Prompt", c["_INITIAL_CRYSTALLIZE_SYSTEM"]),
        agent_turn(
            "Round 1 — Design Hypothesis (5-layer crystallization text graph)",
            (
                "[ Agent proposes full design hypothesis across L0–L5 with CONFIRMED + MY HYPOTHESIS "
                "for each dimension — output is text only ]"
            ),
        ),
        designer_turn(
            "Round 1 — Designer Responds to Text Graph (no image shown)",
            (
                "[ Designer corrects the hypothesis using REVISE / ADD / ACCEPT notation — "
                "reacts to text graph only, no image anchor ]"
            ),
            method_note=(
                "Calls: respond_to_presentation(user_guide, text=design_status, image_path=None)  "
                "— designer sees only the text crystallization graph; no image is passed."
            ),
        ),
        sys_turn("Round 1 — Generate System Prompt", c["_GENERATE_SYSTEM"]),
        agent_turn(
            "Round 1 — Updated Image Prompt Generated",
            "[ Agent synthesises brief + designer corrections into an image-generation prompt ]",
        ),
        # ---- Checkpoint K=1 ----
        checkpoint_turn(
            "Checkpoint K=1 — Image Rendered (NOT shown to designer)",
            "[ Image rendered from the updated prompt — for evaluation only, NOT shown to designer ]",
        ),
    ]
    return turns


# ---------------------------------------------------------------------------
# 5. image_only  (feedback_mode="image")
# ---------------------------------------------------------------------------
def scaffold_image_only() -> list[dict]:
    c = constants["image_only"]
    turns = [
        sys_turn("Agent System Prompt", c["_AGENT_SYSTEM"]),
        user_turn(
            "Initial Brief",
            "[ Designer submits initial brief ]",
        ),
        # ---- Round 1 ----
        agent_turn(
            "Round 1 — Agent Acknowledgement + Image Prompt",
            "[ Agent acknowledges brief and outputs 'Updated design prompt: ...' ]",
        ),
        image_turn(
            "Round 1 — Image Rendered (SHOWN to designer — image only, no caption)",
            "[ Image rendered — designer sees the visual output with NO caption text ]",
        ),
        designer_turn(
            "Round 1 — Designer Feedback (reacts to image only, no text caption seen)",
            "[ Designer provides revision request based solely on the rendered image ]",
            method_note=(
                "Calls: respond_to_presentation(user_guide, text=None, image_path=round_img)  "
                "— designer sees only the rendered image; caption/prompt text is never shown."
            ),
        ),
        # ---- Checkpoint K=1 ----
        checkpoint_turn(
            "Checkpoint K=1 — Image After 1 Feedback Turn",
            "[ Agent generates updated image prompt from revision; image rendered and saved for evaluation ]",
        ),
    ]
    return turns


# ---------------------------------------------------------------------------
# 6. text_and_image_caption  (feedback_mode="caption_and_image")
# ---------------------------------------------------------------------------
def scaffold_text_and_image_caption() -> list[dict]:
    c = constants["text_and_image_caption"]
    turns = [
        sys_turn("Agent System Prompt", c["_AGENT_SYSTEM"]),
        user_turn(
            "Initial Brief",
            "[ Designer submits initial brief ]",
        ),
        # ---- Round 1 ----
        agent_turn(
            "Round 1 — Agent Acknowledgement + Image Prompt (caption)",
            "[ Agent acknowledges brief and outputs 'Updated design prompt: ...' ]",
        ),
        image_turn(
            "Round 1 — Image Rendered (SHOWN to designer alongside caption)",
            "[ Image rendered — designer sees BOTH the caption text AND the rendered image ]",
        ),
        designer_turn(
            "Round 1 — Designer Feedback (reacts to caption text + rendered image)",
            "[ Designer provides revision request based on both the caption and the visual output ]",
            method_note=(
                "Calls: respond_to_presentation(user_guide, text=image_prompt, image_path=round_img)  "
                "— designer sees both the caption (text prompt) and the rendered image; richest signal."
            ),
        ),
        # ---- Checkpoint K=1 ----
        checkpoint_turn(
            "Checkpoint K=1 — Image After 1 Feedback Turn",
            "[ Agent generates updated image prompt from revision; image rendered and saved for evaluation ]",
        ),
    ]
    return turns


# ---------------------------------------------------------------------------
# 7. text_and_image_clarification
#
# Same evolving Q&A algorithm as text_only_clarification (round 1 asks the
# opening questions; round N+ asks evolving follow-ups) -- the only difference
# is that every round also renders and shows an interim image built from the
# answers gathered so far. The designer's single response each round covers
# BOTH channels: answer the questions AND react to the image.
# ---------------------------------------------------------------------------
def scaffold_text_and_image_clarification() -> list[dict]:
    c = constants["text_and_image_clarification"]
    turns = [
        user_turn(
            "Initial Brief",
            "[ Designer submits initial brief ]",
        ),
        # ---- Round 1 ----
        sys_turn("Round 1 — Clarification System Prompt", c["_ROUND1_SYSTEM"]),
        agent_turn(
            "Round 1 — Clarification Questions (3–4 questions)",
            "[ Agent asks 3–4 targeted questions about unspecified design dimensions ]",
        ),
        sys_turn("Round 1 — Generate System Prompt (anchor)", c["_GENERATE_SYSTEM"]),
        image_turn(
            "Round 1 — Anchor Image Rendered (SHOWN alongside the questions)",
            "[ Image rendered from the brief alone (no answers yet) — shown alongside Round 1's questions ]",
        ),
        designer_turn(
            "Round 1 — Designer Answers Questions AND Reacts to Anchor Image",
            "[ Designer writes ONE response: answers the clarification questions AND reacts to the anchor image ]",
            method_note=(
                "Calls: respond_to_presentation(user_guide, text=clar_qs, image_path=anchor_img)  "
                "— single call covers both channels; user_guide instructs the designer to address both."
            ),
        ),
        sys_turn("Checkpoint K=1 — Generate System Prompt", c["_GENERATE_SYSTEM"]),
        checkpoint_turn(
            "Checkpoint K=1 — Image Rendered From Round 1 Answers",
            "[ Agent synthesises Round 1 answers into an image-generation prompt and renders it — "
            "this becomes both the K=1 checkpoint AND the anchor image shown in Round 2 ]",
        ),
    ]
    return turns


# ---------------------------------------------------------------------------
# 8. text_and_image_crystallization
# ---------------------------------------------------------------------------
def scaffold_text_and_image_crystallization() -> list[dict]:
    c = constants["text_and_image_crystallization"]
    turns = [
        user_turn(
            "Initial Brief",
            "[ Designer submits initial brief ]",
        ),
        # ---- Round 1 ----
        sys_turn("Round 1 — Initial Crystallize System Prompt", c["_INITIAL_CRYSTALLIZE_SYSTEM"]),
        agent_turn(
            "Round 1 — Design Hypothesis (5-layer crystallization text graph)",
            (
                "[ Agent proposes full design hypothesis across L0–L5 with CONFIRMED + MY HYPOTHESIS "
                "for each dimension ]"
            ),
        ),
        # Round 1: also generate default anchor image BEFORE designer responds
        sys_turn("Round 1 — Default Render System Prompt", c["_DEFAULT_RENDER_SYSTEM"]),
        agent_turn(
            "Round 1 — Default Anchor Image Prompt",
            "[ Agent generates an image prompt that renders the Round 1 hypothesis exactly as-is, before any corrections ]",
        ),
        image_turn(
            "Round 1 — Default Anchor Image Rendered (SHOWN to designer)",
            "[ Preliminary image rendered from the hypothesis defaults — designer sees this alongside the text graph ]",
        ),
        designer_turn(
            "Round 1 — Designer Responds to Text Graph + Anchor Image",
            (
                "[ Designer corrects the hypothesis using REVISE / ADD / ACCEPT notation — "
                "reacts to BOTH the text crystallization graph AND the anchor image ]"
            ),
            method_note=(
                "Calls: respond_to_presentation(user_guide, text=design_status, image_path=anchor_img)  "
                "— designer sees the text graph AND the preliminary anchor image; dual-channel input."
            ),
        ),
        sys_turn("Round 1 — Generate System Prompt", c["_GENERATE_SYSTEM"]),
        agent_turn(
            "Round 1 — Updated Image Prompt Generated",
            "[ Agent synthesises brief + corrections into an updated image-generation prompt ]",
        ),
        image_turn(
            "Round 1 — Updated Image Rendered (SHOWN to designer in Round 2+)",
            "[ Image rendered from the updated prompt — this becomes the visual anchor for Round 2 ]",
        ),
        # ---- Checkpoint K=1 ----
        checkpoint_turn(
            "Checkpoint K=1 — Snapshot After Round 1",
            "[ Checkpoint saved: Round 1 image is final_image.png for K=1 evaluation ]",
        ),
    ]
    return turns


# ---------------------------------------------------------------------------
# Assemble all agent scaffolds
# ---------------------------------------------------------------------------

AGENTS = [
    {
        "id":    "no_interaction",
        "title": "1. No Interaction",
        "subtitle": "engine.DesignerAgent + presentations.no_interaction — single pass, no designer feedback (K=0)",
        "turns": scaffold_no_interaction(),
    },
    {
        "id":    "text_only_caption",
        "title": "2. Text-Only · Caption",
        "subtitle": "engine.DesignerAgent + presentations.iterative_generation(show_text=True, show_image=False)",
        "turns": scaffold_text_only_caption(),
    },
    {
        "id":    "text_only_clarification",
        "title": "3. Text-Only · Clarification",
        "subtitle": "engine.DesignerAgent + presentations.clarification(show_image=False) — no image shown to designer",
        "turns": scaffold_text_only_clarification(),
    },
    {
        "id":    "text_only_crystallization",
        "title": "4. Text-Only · Crystallization",
        "subtitle": "engine.DesignerAgent + presentations.crystallization(show_image=False) — no image anchor shown",
        "turns": scaffold_text_only_crystallization(),
    },
    {
        "id":    "image_only",
        "title": "5. Image-Only",
        "subtitle": "engine.DesignerAgent + presentations.iterative_generation(show_text=False, show_image=True)",
        "turns": scaffold_image_only(),
    },
    {
        "id":    "text_and_image_caption",
        "title": "6. Text + Image · Caption",
        "subtitle": "engine.DesignerAgent + presentations.iterative_generation(show_text=True, show_image=True)",
        "turns": scaffold_text_and_image_caption(),
    },
    {
        "id":    "text_and_image_clarification",
        "title": "7. Text + Image · Clarification",
        "subtitle": "engine.DesignerAgent + presentations.clarification(show_image=True) — evolving Q&A, image shown every round",
        "turns": scaffold_text_and_image_clarification(),
    },
    {
        "id":    "text_and_image_crystallization",
        "title": "8. Text + Image · Crystallization (Ours)",
        "subtitle": "engine.DesignerAgent + presentations.crystallization(show_image=True) — 5-layer hypothesis + anchor image each round",
        "turns": scaffold_text_and_image_crystallization(),
    },
]

# ---------------------------------------------------------------------------
# Color scheme constants
# ---------------------------------------------------------------------------

COLORS = {
    "SYSTEM":      {"bg": "#e8eaf6", "label": "#3949ab", "border": "#9fa8da"},
    "USER":        {"bg": "#f3e5f5", "label": "#6a1b9a", "border": "#ce93d8"},
    "AGENT":       {"bg": "#e3f2fd", "label": "#1565c0", "border": "#90caf9"},
    "DESIGNER":    {"bg": "#e8f5e9", "label": "#2e7d32", "border": "#a5d6a7"},
    "IMAGE":       {"bg": "#fce4ec", "label": "#880e4f", "border": "#f48fb1"},
    "CHECKPOINT":  {"bg": "#fff3e0", "label": "#e65100", "border": "#ffcc80"},
    "PLACEHOLDER": {"bg": "#fafafa", "border": "#bdbdbd"},
}

# ---------------------------------------------------------------------------
# HTML rendering helpers
# ---------------------------------------------------------------------------

def esc(text: str) -> str:
    return html.escape(text)

def render_system_content(content: str) -> str:
    """Render a system prompt block: collapsed by default, expandable."""
    lines = content.split("\n")
    preview_lines = lines[:3]
    preview = esc("\n".join(preview_lines))
    full    = esc(content)
    uid = id(content) & 0xFFFFFF  # cheap unique id
    return f"""
        <div class="sys-preview" id="preview-{uid}">{preview}<span class="ellipsis"> …</span>
            <button class="toggle-btn" onclick="toggleSys({uid})">Show full prompt</button>
        </div>
        <div class="sys-full hidden" id="full-{uid}">{full}
            <button class="toggle-btn" onclick="toggleSys({uid})">Collapse</button>
        </div>"""

def render_placeholder(text: str, method_note: str = None) -> str:
    note_html = ""
    if method_note:
        note_html = f'<div class="method-note">{esc(method_note)}</div>'
    return f"""
        <div class="placeholder">{esc(text)}</div>{note_html}"""

def render_turn(turn: dict, idx: int) -> str:
    t = turn["type"]
    c = COLORS[t]
    label = esc(turn["label"])

    if t == "SYSTEM":
        content_html = render_system_content(turn["content"])
    else:
        content_html = render_placeholder(turn["placeholder"], turn.get("method_note"))

    return f"""
    <div class="turn-card" style="background:{c['bg']};border-left:4px solid {c['border']}">
      <div class="turn-header">
        <span class="turn-badge" style="background:{c['label']}">{t}</span>
        <span class="turn-label" style="color:{c['label']}">{label}</span>
        <span class="turn-num">#{idx + 1}</span>
      </div>
      <div class="turn-body">{content_html}
      </div>
    </div>"""


def render_agent_panel(agent: dict) -> str:
    turns_html = "\n".join(render_turn(t, i) for i, t in enumerate(agent["turns"]))
    return f"""
  <div id="panel-{agent['id']}" class="agent-panel hidden">
    <div class="agent-header">
      <h2>{esc(agent['title'])}</h2>
      <p class="agent-subtitle">{esc(agent['subtitle'])}</p>
    </div>
    <div class="timeline">
{turns_html}
    </div>
  </div>"""


def render_tab(agent: dict, active: bool) -> str:
    cls = "tab active" if active else "tab"
    return (
        f'<button class="{cls}" '
        f'onclick="showAgent(\'{agent["id"]}\')">'
        f'{esc(agent["title"])}'
        f"</button>"
    )


# ---------------------------------------------------------------------------
# Full HTML document
# ---------------------------------------------------------------------------

def build_html() -> str:
    tabs_html   = "\n    ".join(render_tab(a, i == 0) for i, a in enumerate(AGENTS))
    panels_html = "\n".join(render_agent_panel(a) for a in AGENTS)
    first_id    = AGENTS[0]["id"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Proactive Design Assistant — Conversation Scaffolds</title>
<style>
  *, *::before, *::after {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    margin: 0; padding: 0;
    background: #f5f5f5; color: #212121;
  }}
  header {{
    background: #1a237e; color: #fff;
    padding: 20px 32px 16px;
  }}
  header h1 {{ margin: 0 0 4px; font-size: 1.5rem; }}
  header p  {{ margin: 0; font-size: 0.85rem; opacity: 0.8; }}

  /* Tab bar */
  .tab-bar {{
    display: flex; flex-wrap: wrap; gap: 4px;
    background: #283593; padding: 10px 32px;
    position: sticky; top: 0; z-index: 100;
    box-shadow: 0 2px 4px rgba(0,0,0,.3);
  }}
  .tab {{
    padding: 7px 14px; border: none; border-radius: 4px;
    background: #3949ab; color: #c5cae9;
    cursor: pointer; font-size: 0.82rem; font-weight: 500;
    transition: background 0.15s, color 0.15s;
  }}
  .tab:hover  {{ background: #5c6bc0; color: #fff; }}
  .tab.active {{ background: #fff; color: #1a237e; }}

  /* Main content */
  .content {{ padding: 24px 32px; max-width: 1100px; margin: 0 auto; }}

  /* Agent panel */
  .agent-panel {{ display: none; }}
  .agent-panel.visible {{ display: block; }}
  .hidden {{ display: none !important; }}

  .agent-header {{ margin-bottom: 20px; }}
  .agent-header h2 {{ margin: 0 0 4px; color: #1a237e; font-size: 1.3rem; }}
  .agent-subtitle  {{ margin: 0; color: #616161; font-size: 0.88rem; }}

  /* Timeline */
  .timeline {{
    display: flex; flex-direction: column; gap: 14px;
  }}

  /* Turn card */
  .turn-card {{
    border-radius: 8px;
    padding: 14px 18px;
    box-shadow: 0 1px 3px rgba(0,0,0,.08);
  }}
  .turn-header {{
    display: flex; align-items: center; gap: 10px;
    margin-bottom: 10px;
  }}
  .turn-badge {{
    display: inline-block;
    color: #fff; font-size: 0.72rem; font-weight: 700;
    padding: 2px 8px; border-radius: 3px;
    letter-spacing: 0.04em; text-transform: uppercase;
    white-space: nowrap;
  }}
  .turn-label {{
    font-weight: 600; font-size: 0.93rem; flex: 1;
  }}
  .turn-num {{
    font-size: 0.75rem; color: #9e9e9e; white-space: nowrap;
  }}

  /* System prompt content */
  .turn-body {{
    font-size: 0.86rem;
  }}
  .sys-preview, .sys-full {{
    background: rgba(255,255,255,0.55); border-radius: 4px;
    padding: 10px 12px;
    white-space: pre-wrap; word-break: break-word;
    font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
    font-size: 0.82rem; line-height: 1.55;
    border: 1px solid rgba(0,0,0,0.08);
  }}
  .ellipsis {{ color: #9e9e9e; }}
  .toggle-btn {{
    display: inline-block; margin-top: 8px; margin-left: 0;
    padding: 3px 10px; border: 1px solid #bdbdbd;
    border-radius: 3px; background: #fff;
    color: #555; font-size: 0.78rem; cursor: pointer;
  }}
  .toggle-btn:hover {{ background: #f0f0f0; }}

  /* Placeholder */
  .placeholder {{
    border: 1.5px dashed #bdbdbd;
    background: #fafafa;
    border-radius: 4px;
    padding: 10px 14px;
    color: #616161; font-style: italic;
    font-size: 0.86rem; line-height: 1.5;
  }}
  .method-note {{
    margin-top: 8px;
    font-size: 0.78rem;
    color: #455a64;
    background: rgba(0,0,0,0.04);
    border-radius: 3px;
    padding: 6px 10px;
    font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
    white-space: pre-wrap;
  }}
</style>
</head>
<body>

<header>
  <h1>Proactive Design Assistant — Conversation Scaffolds</h1>
  <p>Audit view: actual system prompts (collapsible) + placeholder slots for LLM outputs.
     One K=1 cycle shown per multi-round agent.</p>
</header>

<div class="tab-bar">
    {tabs_html}
</div>

<div class="content">
{panels_html}
</div>

<script>
  // Show the first panel on load
  document.getElementById('panel-{first_id}').classList.add('visible');

  function showAgent(id) {{
    document.querySelectorAll('.agent-panel').forEach(p => {{
      p.classList.remove('visible');
    }});
    document.querySelectorAll('.tab').forEach(t => {{
      t.classList.remove('active');
    }});
    document.getElementById('panel-' + id).classList.add('visible');
    event.currentTarget.classList.add('active');
  }}

  function toggleSys(uid) {{
    const preview = document.getElementById('preview-' + uid);
    const full    = document.getElementById('full-' + uid);
    if (preview.classList.contains('hidden')) {{
      preview.classList.remove('hidden');
      full.classList.add('hidden');
    }} else {{
      preview.classList.add('hidden');
      full.classList.remove('hidden');
    }}
  }}
</script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    out_path = Path(__file__).parent / "scaffold.html"
    html_content = build_html()
    out_path.write_text(html_content, encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024
    print(f"Written: {out_path}")
    print(f"Size:    {size_kb:.1f} KB  ({out_path.stat().st_size:,} bytes)")
    print(f"Agents:  {len(AGENTS)}")
    total_turns = sum(len(a['turns']) for a in AGENTS)
    print(f"Turns:   {total_turns} across all agents")
