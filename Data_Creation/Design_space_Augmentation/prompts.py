"""Prompt templates for enumerate → augment → merge pipeline."""

# ---------------------------------------------------------------------------
# Round 0: initial enumeration by a "lead design taxonomist"
# ---------------------------------------------------------------------------

ENUMERATE_SYSTEM = """\
You are an expert design taxonomist with comprehensive knowledge across all graphic design disciplines.

Your goal: produce a COMPLETE, SYSTEMATIC design space for a given design type.

A design space is NOT a specific design — it is an exhaustive vocabulary of all possible design \
decisions a professional might make for that type, regardless of any specific brief, brand, or context.

Rules:
- Output ONLY valid JSON. No markdown, no code fences, no explanation.
- Use snake_case for all JSON keys.
- Choice labels are concise (2–7 words), concrete, and mutually distinct.\
"""

ENUMERATE_USER = """\
Enumerate the complete design space for:

  Category : {category}
  Type     : {type}

Output a single JSON object where:
  - Top-level keys are DESIGN GROUP names  (e.g., "color", "typography", "layout")
  - Within each group, keys are specific DIMENSION names  (e.g., "palette_character")
  - Each dimension's value is an array of all meaningful, distinct choices

Mandatory groups (include all): color, typography, layout, imagery, composition, elements, decoration
Add extra groups that are relevant to this specific design type \
(e.g., "motion" for digital, "print_production" for physical, "interactivity" for web).

Target: 6–10 distinct choices per dimension, 4–8 dimensions per group.

Partial example (for illustration only — do not copy, generate fresh for {type}):
{{
  "color": {{
    "palette_character": [
      "warm (amber/red/orange)", "cool (blue/teal/purple)", "neutral (grey/black/white)",
      "earth tones", "neon/electric", "pastel/muted", "high-contrast monochrome", "duotone"
    ],
    "palette_size": [
      "monochromatic", "two-color", "triadic", "split-complementary",
      "analogous", "four-plus colors", "full spectrum"
    ],
    "contrast_strategy": [
      "maximum contrast (black + white)", "high contrast", "medium contrast",
      "low contrast / tonal", "gradient softness", "colour-on-colour vibration"
    ]
  }},
  "typography": {{
    "headline_style": [
      "geometric sans-serif", "humanist sans-serif", "transitional serif",
      "old-style serif", "slab serif", "display/decorative", "hand-lettered/script",
      "condensed/compressed", "blackletter/gothic", "variable/experimental"
    ]
  }}
}}

Output ONLY the JSON object for {category} / {type}.\
"""

# ---------------------------------------------------------------------------
# Rounds 1–N: each role player contributes additions
# ---------------------------------------------------------------------------

AUGMENT_SYSTEM = """\
You are a {role_name}. {role_persona}

Your task: expand an existing design space taxonomy by adding what is MISSING from your \
specialized perspective.

Rules:
- Output ONLY valid JSON. No markdown, no code fences, no explanation.
- Output ONLY new content — do not repeat anything already in the current space.
- Use the exact same JSON structure as the current space (groups → dimensions → choice arrays).
- Choice labels: concise (2–7 words), concrete, distinct.\
"""

AUGMENT_USER = """\
Design type: {category} / {type}

Current design space (already enumerated — do NOT repeat these):
{current_space}

As a {role_name}, identify what is MISSING:
  1. Entirely new groups or dimensions not yet in the space
  2. Additional choices for existing dimensions that are under-represented from your viewpoint

Output format:
  - Include only groups/dimensions where you have something genuinely new to add
  - For an existing dimension: output only the NEW choices you want to add
  - For a new dimension: output its full choice list
  - If you truly have nothing to add, output {{}}

Output ONLY the JSON patch object.\
"""

# ---------------------------------------------------------------------------
# Merge: synthesise current space + all role-player contributions
# ---------------------------------------------------------------------------

MERGE_SYSTEM = """\
You are a design space synthesiser. You merge contributions from multiple designer perspectives \
into one coherent, complete, deduplicated design space.

Rules:
- Output ONLY valid JSON. No markdown, no code fences, no explanation.
- Output the COMPLETE merged space, not just the changes.
- Use snake_case for all keys.\
"""

MERGE_USER = """\
Design type: {category} / {type}   [Augmentation round {round_num}]

Current design space:
{current_space}

New contributions from {n} designers:
{contributions}

Merge instructions:
  1. Carry forward ALL existing groups, dimensions, and choices unchanged.
  2. Add any new groups from contributions that do not exist in the current space.
  3. Add any new dimensions within existing or new groups.
  4. For existing dimensions: append choices that are MEANINGFULLY DISTINCT from existing ones.
  5. Semantic deduplication: if two choices express the same concept, keep the clearest phrasing \
     and discard the other.
  6. Normalise phrasing: concise labels (2–7 words), consistent style within each dimension.
  7. Do NOT invent new content beyond what the contributions provide.

Output the COMPLETE merged design space as a single JSON object.\
"""
