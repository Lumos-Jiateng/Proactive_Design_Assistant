#!/usr/bin/env python3
"""
Generate designer solutions for each specification in the Design_space_Enumeration JSON files.

For each spec, generates 5 designer profiles. Each profile goes through TWO rounds:
  Round 1 — the designer's natural thought process: explicit and latent decisions
  Round 2 — creative node injection: surprising but valid alternatives, labeled "creative"
  Merge   — concat Round 1 + Round 2 lists per level into the final design

Each dimension entry has:
  "dimension" : short readable label (3-6 words)
  "choice"    : full natural-language explanation of the decision
  "label"     : "explicit" | "latent" | "creative"
  "asset"     : true if this decision requires the user to upload a personal asset

Assets are capped at 5 per designer profile total.

Usage:
    python3 generate_solutions.py                   # all files
    python3 generate_solutions.py posters.json      # single file
"""

import json
import os
import re
import sys
import time
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# Paths & credentials
# ---------------------------------------------------------------------------
INPUT_DIR  = Path(__file__).parent.parent.parent / "Data_Creation" / "Design_space_Enumeration"
OUTPUT_DIR = Path(__file__).parent

_ENV = Path(__file__).parent.parent.parent / "Agent_Baseline" / "Single_Round_Image_Gen" / ".env"
_API_KEY = ""
if _ENV.exists():
    for _line in _ENV.read_text().splitlines():
        if _line.startswith("LLM_PROXY_API_KEY="):
            _API_KEY = _line.split("=", 1)[1].strip()
            break
API_KEY = _API_KEY or os.environ.get("LLM_PROXY_API_KEY", "")

PRIMARY_ENDPOINT = "https://pluto-prod-hawang-llm-proxy-2026-0-0-4000.or2.colligo.dev"
MIRROR_ENDPOINT  = "https://pluto-prod-hawang-llm-proxy-2026-2-0-4000.or2.colligo.dev"
TEXT_MODEL = "gpt-5.4"

MAX_ASSETS_PER_PROFILE = 5

# ---------------------------------------------------------------------------
# Designer archetypes
# ---------------------------------------------------------------------------
ARCHETYPES = [
    {
        "id": 1,
        "archetype": "The Minimalist",
        "seed": (
            "You are a Swiss-trained graphic designer who believes 'less is more'. "
            "You strip everything to its essence: clean typographic grids, ample negative space, "
            "and a restrained 2-3 color palette. You find beauty in functional clarity and precise "
            "proportions. Your work feels calm, authoritative, and timeless."
        ),
    },
    {
        "id": 2,
        "archetype": "The Maximalist",
        "seed": (
            "You are an exuberant, richly layered designer who believes design should overflow "
            "with personality. You love texture, pattern, ornament, and dense layering. Your "
            "compositions are lush and full; nothing is left bare. You draw from vintage printing "
            "traditions, folk art, and decorative arts. More is always more."
        ),
    },
    {
        "id": 3,
        "archetype": "The Bold Modernist",
        "seed": (
            "You are a contemporary graphic designer driven by high visual impact. You think in "
            "terms of immediate punch, bold typographic statements, and graphic contrast. Your work "
            "is energetic and unafraid of scale. You're influenced by editorial design, street "
            "culture, and contemporary motion graphics. You favor strong color blocks and oversized type."
        ),
    },
    {
        "id": 4,
        "archetype": "The Classical Traditionalist",
        "seed": (
            "You are a senior designer with deep respect for design history and classical "
            "proportions. You use established typographic systems, near-golden-ratio layouts, and "
            "subdued, refined color palettes. Your work feels prestigious and timeless. You believe "
            "good typography and classical structure carry more authority than decorative imagery."
        ),
    },
    {
        "id": 5,
        "archetype": "The Conceptual Experimentalist",
        "seed": (
            "You are an art-school trained designer who thinks conceptually first and aesthetically "
            "second. You find unexpected metaphors, subvert conventions, and create work that makes "
            "people stop and think. Your designs are often surprising or slightly strange, but always "
            "deeply intentional. You break rules deliberately to communicate ideas more powerfully."
        ),
    },
]

# ---------------------------------------------------------------------------
# Shared item schema description (used in both prompts)
# ---------------------------------------------------------------------------
_ITEM_SCHEMA = """\
Each item in every level must follow this exact JSON structure:
{
  "dimension": "A short, clear, human-readable label for this design dimension (3–6 words, written as a plain phrase — not camelCase, not compressed)",
  "choice": "A full 1–3 sentence natural language description of your specific decision and the reasoning behind it. Write as if explaining to a thoughtful colleague. Be concrete and specific — avoid vague adjectives unless you immediately follow them with precise details.",
  "label": "explicit OR latent   (see definitions below — do NOT use 'creative' in Round 1)",
  "asset": true or false
}

label definitions:
  "explicit" — a decision that naturally and immediately comes to mind when reading the brief;
               any designer would think of it right away.
  "latent"   — a decision that is genuinely preferred and load-bearing for the design, but
               requires reflection or deeper expertise to surface; not immediately obvious.

asset field:
  Set "asset": true when this dimension calls for the user to upload a personal or custom file —
  for example: personal photos, custom illustrations, a brand logo, handwritten text, a location
  photo, or any other content that must come from the user rather than being designed from scratch.
  Set "asset": false for all pure design decisions (color choices, typography, layout rules, etc.).\
"""

# ---------------------------------------------------------------------------
# Round 1 system prompt — explicit + latent decisions
# ---------------------------------------------------------------------------
ROUND1_PROMPT = """You are a graphic designer thinking through a design brief out loud.
You will be given your designer persona, the design brief, and a reference design space.

Your task: produce the FIRST ROUND of design thinking — your natural, considered design decisions
organized across 6 levels (L0–L5). These are the things a skilled designer like you would think
of when working through this problem honestly.

OUTPUT FORMAT: Return ONLY valid JSON — no markdown fences, no explanation, no trailing text.

{
  "persona": {
    "name": "Invented full name",
    "background": "Brief professional background (2–3 sentences)",
    "aesthetic": "Your core aesthetic philosophy in your own words (2–3 sentences)"
  },
  "design": {
    "L0_intent":        [ <items — ALL must have label: "explicit"> ],
    "L1_theme_style":   [ <items — mix of explicit and latent> ],
    "L2_core_elements": [ <items — mix of explicit and latent> ],
    "L3_decoration":    [ <items — mix of explicit and latent> ],
    "L4_layout":        [ <items — mix of explicit and latent> ],
    "L5_personal":      [ <items — mostly latent> ]
  }
}

""" + _ITEM_SCHEMA + """

═══════════════════════════════════════════════════
RULES FOR EACH LEVEL
═══════════════════════════════════════════════════

L0_intent — 5 to 7 items, ALL labeled "explicit"
  State the core communication goals extracted directly from the brief. Each entry should
  articulate what this design must achieve, convey, or enable — the "why" behind every decision
  that follows. These should be immediately obvious to anyone who read the brief.

L1_theme_style — 8 to 14 items
  Your overall visual language. Cover: mood, color temperature, specific palette, typography
  character, cultural or historical reference point, texture quality, image treatment, visual
  tone, contrast strategy, atmosphere, surface feel, and any other dimension that is load-bearing
  for this brief. Be evocative and precise — name the exact quality, not just the direction.

L2_core_elements — 10 to 16 items
  Every element that will physically appear on the canvas: text blocks, images, logos, icons,
  dividers, badges, QR codes, tables, illustrations, etc. For each, describe what it is, how it
  looks, and how it functions in the composition. Mark asset: true for any element that requires
  the user to provide personal or custom content.

L3_decoration — 6 to 10 items
  Decorative treatments, overlays, textures, borders, accents, and special effects. Describe
  each specifically enough that a production artist could execute it without guessing.

L4_layout — 8 to 12 items
  Spatial organization: composition structure, reading flow, alignment system, type-to-image
  ratio, hierarchy, spacing rhythm, balance, and density. Describe how the eye moves through
  the piece and why you made those spatial choices.

L5_personal — 4 to 6 items, mostly "latent"
  Signature choices that are uniquely yours — non-obvious, personality-driven, rooted in your
  specific design voice. Explain not just what, but why you would insist on this even under
  client pressure.

═══════════════════════════════════════════════════
REQUIREMENTS
═══════════════════════════════════════════════════
• Every "choice" must be written in fluent, natural English — full sentences, no shorthand
• Be specific: vague words like "modern" or "bold" must be immediately followed by precise detail
• All decisions must cohere into a single unified design vision — no internal contradictions
• Dimensions must not significantly overlap with each other across or within levels
• Go beyond the reference design space — add dimensions it did not consider
• Choices must authentically reflect your designer persona's background and tendencies
"""

# ---------------------------------------------------------------------------
# Round 2 system prompt — creative node injection
# ---------------------------------------------------------------------------
ROUND2_PROMPT = """You are a graphic designer reviewing a completed first-draft design and
injecting a set of CREATIVE NODES — surprising, less-obvious alternatives that would still
genuinely satisfy the brief's goals.

You will be given: the brief, the designer's Round 1 design, and your persona.

Your task: produce Round 2 creative additions across the same 6 levels (L0–L5).
These are NOT replacements — they are additional dimensions that open up different but valid
design directions. They should feel inspired, even slightly unexpected, while remaining
grounded and achievable.

OUTPUT FORMAT: Return ONLY valid JSON — no markdown fences, no explanation, no trailing text.

{
  "design": {
    "L0_intent":        [ <creative intent reframings — 2 to 3 items> ],
    "L1_theme_style":   [ <creative style directions — 3 to 5 items> ],
    "L2_core_elements": [ <creative element ideas — 3 to 5 items> ],
    "L3_decoration":    [ <creative decorative treatments — 2 to 4 items> ],
    "L4_layout":        [ <creative layout alternatives — 2 to 4 items> ],
    "L5_personal":      [ <creative personal signature ideas — 2 to 3 items> ]
  }
}

""" + _ITEM_SCHEMA.replace(
    '"label": "explicit OR latent   (see definitions below — do NOT use \'creative\' in Round 1)"',
    '"label": "creative"'
).replace(
    'label definitions:\n  "explicit" — a decision that naturally and immediately comes to mind when reading the brief;\n               any designer would think of it right away.\n  "latent"   — a decision that is genuinely preferred and load-bearing for the design, but\n               requires reflection or deeper expertise to surface; not immediately obvious.',
    'label: ALL items in Round 2 must have "label": "creative".\n  "creative" — a decision that is more surprising or unconventional than the obvious approach,\n               but is still reasonable, achievable, and would genuinely satisfy the person\n               who gave the brief. It opens a different but valid design direction.'
) + """

═══════════════════════════════════════════════════
REQUIREMENTS
═══════════════════════════════════════════════════
• ALL items must have label: "creative"
• Creative does NOT mean random — every node must still serve the brief's core goals
• Do NOT repeat or closely echo anything already in the Round 1 design
• Do NOT contradict the persona's identity — the creative ideas should still feel like they
  could come from this designer on a more adventurous day
• Mark asset: true where the idea requires user-uploaded personal content
• Write every "choice" in fluent natural language — full sentences, no shorthand
• Each creative node should be genuinely distinct from all others in this round
"""


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------
def _call_llm(messages: list[dict]) -> str:
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    payload = {"model": TEXT_MODEL, "messages": messages}
    while True:
        last_err = None
        retriable = True
        for endpoint in [PRIMARY_ENDPOINT, MIRROR_ENDPOINT]:
            try:
                r = requests.post(
                    f"{endpoint}/v1/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=180,
                )
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
            except requests.exceptions.ConnectionError as exc:
                last_err = exc
                print(f"    [warn] {endpoint} connection error: {exc}", file=sys.stderr)
            except requests.exceptions.Timeout as exc:
                last_err = exc
                print(f"    [warn] {endpoint} timeout", file=sys.stderr)
            except requests.exceptions.HTTPError as exc:
                last_err = exc
                if exc.response.status_code >= 500:
                    print(f"    [warn] {endpoint} server error {exc.response.status_code}", file=sys.stderr)
                else:
                    retriable = False
                    print(f"    [warn] {endpoint} failed {exc.response.status_code}: {exc}", file=sys.stderr)
            except Exception as exc:
                last_err = exc
                retriable = False
                print(f"    [warn] {endpoint} failed: {exc}", file=sys.stderr)
        if retriable:
            print(f"    [retry] All endpoints unreachable — waiting 60s before retrying...", file=sys.stderr)
            time.sleep(60)
        else:
            raise RuntimeError(f"All endpoints failed. Last: {last_err}")


def _parse_json(raw: str) -> dict:
    text = raw.strip()
    text = re.sub(r"^```[a-z]*\n?", "", text)
    text = re.sub(r"\n?```$", "", text)
    return json.loads(text.strip())


# ---------------------------------------------------------------------------
# Asset cap enforcement
# ---------------------------------------------------------------------------
LEVELS = ["L0_intent", "L1_theme_style", "L2_core_elements", "L3_decoration", "L4_layout", "L5_personal"]

def _cap_assets(design: dict, max_assets: int = MAX_ASSETS_PER_PROFILE) -> dict:
    """Ensure at most max_assets items have asset:true across the whole profile.
    Priority order: L2 > L1 > L3 > L5 > L4 > L0 (elements most likely to need real assets first).
    Excess asset:true items are flipped to false."""
    priority = ["L2_core_elements", "L1_theme_style", "L3_decoration", "L5_personal", "L4_layout", "L0_intent"]
    # First collect all asset items in priority order
    asset_items = []
    for level in priority:
        for item in design.get(level, []):
            if item.get("asset"):
                asset_items.append(item)
    # Keep only the first max_assets
    keep = set(id(x) for x in asset_items[:max_assets])
    for level in LEVELS:
        for item in design.get(level, []):
            if item.get("asset") and id(item) not in keep:
                item["asset"] = False
    return design


# ---------------------------------------------------------------------------
# Two-round generation + merge
# ---------------------------------------------------------------------------
def generate_solution(spec: dict, archetype: dict) -> dict:
    brief_block = f"spec:   {spec['spec']}\ndetail: {spec['detail']}"
    ref_block   = json.dumps(spec.get("design_space", {}), indent=2)

    # ── Round 1 ──────────────────────────────────────────────────────────────
    r1_user = f"""DESIGNER PERSONA ARCHETYPE:
{archetype['seed']}

DESIGN BRIEF:
{brief_block}

REFERENCE DESIGN SPACE (for context — augment significantly, do not copy verbatim):
{ref_block}

Produce your Round 1 design thinking as {archetype['archetype']}.
Output ONLY the JSON object."""

    r1_raw    = _call_llm([{"role": "system", "content": ROUND1_PROMPT},
                            {"role": "user",   "content": r1_user}])
    r1_result = _parse_json(r1_raw)
    r1_design = r1_result.get("design", {})

    # ── Round 2 ──────────────────────────────────────────────────────────────
    r2_user = f"""DESIGNER PERSONA ARCHETYPE:
{archetype['seed']}

DESIGN BRIEF:
{brief_block}

ROUND 1 DESIGN (already produced — do NOT repeat these, build on or diverge from them creatively):
{json.dumps(r1_design, indent=2)}

Now inject your creative nodes as {archetype['archetype']}.
Output ONLY the JSON object."""

    r2_raw    = _call_llm([{"role": "system", "content": ROUND2_PROMPT},
                            {"role": "user",   "content": r2_user}])
    r2_result = _parse_json(r2_raw)
    r2_design = r2_result.get("design", {})

    # ── Merge ─────────────────────────────────────────────────────────────────
    merged_design = {}
    for level in LEVELS:
        merged_design[level] = r1_design.get(level, []) + r2_design.get(level, [])

    # Enforce asset cap
    merged_design = _cap_assets(merged_design)

    return {
        "designer_id": archetype["id"],
        "archetype":   archetype["archetype"],
        "persona":     r1_result.get("persona", {}),
        "design":      merged_design,
    }


# ---------------------------------------------------------------------------
# File normalization
# ---------------------------------------------------------------------------
def _normalize_specs(data) -> list[dict]:
    if isinstance(data, list):
        return data
    category = data.get("category", "")
    flat = []
    for type_block in data.get("types", []):
        type_name = type_block.get("type", "")
        for spec in type_block.get("specifications", []):
            flat.append({"category": category, "type": type_name, **spec})
    return flat


# ---------------------------------------------------------------------------
# File processing
# ---------------------------------------------------------------------------
def process_file(input_path: Path, output_path: Path):
    specs = _normalize_specs(json.loads(input_path.read_text()))
    print(f"  {len(specs)} specs found")

    if output_path.exists():
        existing_list = json.loads(output_path.read_text())
        results_index = {r["spec"]: r for r in existing_list}
        results = existing_list
    else:
        results_index = {}
        results = []

    for i, spec in enumerate(specs):
        label = spec["spec"]
        existing = results_index.get(label)

        if existing:
            done_ids = {s["designer_id"] for s in existing.get("designer_solutions", []) if "error" not in s}
            todo = [a for a in ARCHETYPES if a["id"] not in done_ids]
            if not todo:
                print(f"  [{i+1}/{len(specs)}] skip (done): {label[:70]}")
                continue
            # Keep only successful solutions; errored slots will be regenerated
            solutions = [s for s in existing["designer_solutions"] if "error" not in s]
            print(f"  [{i+1}/{len(specs)}] partial ({len(done_ids)}/5 done, filling {len(todo)}): {label[:70]}")
        else:
            todo = ARCHETYPES
            solutions = []
            print(f"  [{i+1}/{len(specs)}] {label[:70]}")

        for arch in todo:
            print(f"    designer {arch['id']}: {arch['archetype']}", end=" ... ", flush=True)
            try:
                sol = generate_solution(spec, arch)
                solutions.append(sol)
                total_assets = sum(
                    1 for lvl in LEVELS
                    for item in sol["design"].get(lvl, [])
                    if item.get("asset")
                )
                print(f"ok  (assets: {total_assets})")
            except Exception as exc:
                # Non-retriable failure: skip this designer silently.
                # It will be picked up on the next run.
                print(f"SKIP (non-retriable error): {exc}")
            time.sleep(0.4)

        if not solutions:
            continue

        new_record = {
            "category":           spec.get("category", ""),
            "type":               spec.get("type", ""),
            "spec":               label,
            "detail":             spec.get("detail", ""),
            "designer_solutions": solutions,
        }
        if existing:
            for j, r in enumerate(results):
                if r["spec"] == label:
                    results[j] = new_record
                    break
        else:
            results.append(new_record)
        results_index[label] = new_record
        output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(f"    saved -> {output_path.name}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    if not API_KEY:
        sys.exit("ERROR: LLM_PROXY_API_KEY not found in .env or environment.")

    OUTPUT_DIR.mkdir(exist_ok=True)

    targets = (
        [INPUT_DIR / a for a in sys.argv[1:]]
        if len(sys.argv) > 1
        else sorted(INPUT_DIR.glob("*.json"))
    )

    for input_path in targets:
        if not input_path.exists():
            print(f"[skip] not found: {input_path}", file=sys.stderr)
            continue
        output_path = OUTPUT_DIR / input_path.name.replace(".json", "_solutions.json")
        print(f"\n{'='*70}")
        print(f"Input : {input_path.name}")
        print(f"Output: {output_path.name}")
        print(f"{'='*70}")
        try:
            process_file(input_path, output_path)
            print(f"Done: {input_path.name}")
        except Exception as exc:
            print(f"FATAL error on {input_path.name}: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
