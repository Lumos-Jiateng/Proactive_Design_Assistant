"""
DesignerUserAgent — simulates a designer in all pipeline interactions.

Visibility rules:
  - Initial brief (get_briefing):        explicit intents only (+ asset refs)
  - respond_to_presentation():           explicit + latent + creative (surfaces
                                          only what the round's presented
                                          content -- text and/or image --
                                          actually triggers)

Briefing cache:
  - get_briefing() generates the initial brief ONCE and caches it to disk.
  - All pipeline agents call get_briefing() to get the same brief text and
    asset paths, ensuring identical starting conditions across pipelines.

Intent revision tracking:
  - The designer may revise explicit requirements mid-interaction when they
    discover conflicts with the overall design. Each revision must be flagged
    inline using the structured INTENT REVISION marker.
  - All revisions are recorded and can be retrieved via get_revisions().
  - get_all_intents_text() always returns the current (possibly revised) values.
  - get_all_intents() returns the full list of intent dicts with revised choices.

Token burden tracking:
  - Every user-generated text and agent-text-the-user-reads is counted in tokens.
  - get_token_burden() returns total and per-step counts (text only, no images).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.data_loader import get_intents, load_assets_mapping, ASSETS_MAPPING_PATH, ASSETS_DIR
from shared.assets import get_asset_b64, get_asset_path, make_image_content_part

_BRIEFING_DIR = Path(__file__).resolve().parent / "briefings"

# ── articulation-level trait (personality dimension, not a design intent) ────
#
# Sampled once per unique designer persona name by
# User_Modeling/resampling/sample_articulation_levels.py and cached to
# articulation_levels.json. This scales how MUCH a designer generally
# volunteers/reveals and how tersely they phrase things -- uniformly across
# every pipeline and round. It must never override the content-driven
# relation-strength logic in _USER_REFLECT_SYS that decides WHAT gets
# revealed each round, and must never change the relative amount different
# pipelines naturally surface (a richer round still surfaces more than a
# sparser one, regardless of this trait).

_ARTICULATION_LEVELS_PATH = (
    Path(__file__).resolve().parents[1] / "resampling" / "articulation_levels.json"
)

_ARTICULATION_LEVEL_TEXT = {
    "most_articulate": {
        "reflect": (
            "You are unusually forthcoming. When something is genuinely triggered "
            "by this round's content -- even a borderline case -- you tend to voice "
            "it rather than let it pass quietly."
        ),
        "articulate": (
            "You tend to elaborate a little when you explain a correction -- a "
            "short reason alongside it feels natural to you, though you still keep "
            "each point to a sentence or two, never a paragraph."
        ),
    },
    "medium_articulate": {
        "reflect": (
            "You reveal at an ordinary, unexaggerated rate: things genuinely "
            "triggered by this round's content get voiced; truly borderline cases "
            "are a toss-up, not a lean either way."
        ),
        "articulate": (
            "You state each correction plainly, adding a short reason only when it "
            "actually clarifies what you want."
        ),
    },
    "less_articulate": {
        "reflect": (
            "You are naturally more reserved. You only voice what feels clearly "
            "worth mentioning, and let more borderline or minor observations pass "
            "without comment."
        ),
        "articulate": (
            "You are a person of few words. State the correction plainly and stop "
            "-- skip the explanation unless it's genuinely necessary to be "
            "understood."
        ),
    },
}


def _load_articulation_levels() -> dict:
    try:
        return json.loads(_ARTICULATION_LEVELS_PATH.read_text())
    except Exception:
        return {}


# ── revision format instruction (appended to the initial-brief prompt only --
#    mid-interaction revisions are decided by the dedicated _reflect step below) ─

_REVISION_INSTRUCTION = """

--- REQUIREMENT REVISIONS ---
You may revise any of your stated requirements (explicit, latent, or creative) during \
this interaction if you discover they conflict with the overall design direction, with \
each other, or with what the AI assistant has shown you.

If you revise any requirement, you MUST declare each change using EXACTLY this format \
(at the end of your RESPONSE section):

INTENT REVISION: <dimension name> | OLD: <brief old value> | NEW: <new specification> | REASON: <why this changed>

Rules:
- Use this marker ONLY for requirements you are actively changing.
- Zero revisions is completely normal — only include the line if genuinely changing something.
- Each revision gets its own line.
- Be honest about conflicts — do not force requirements that clearly cannot coexist."""

# ── regex to parse revision markers from user responses ──────────────────────

_REVISION_RE = re.compile(
    r'INTENT REVISION:\s*([^|]+)\|\s*OLD:\s*([^|]+)\|\s*NEW:\s*([^|]+)\|\s*REASON:\s*(.+)',
    re.IGNORECASE,
)

# ── system prompts ────────────────────────────────────────────────────────────

_INITIAL_SYS = """\
You are a professional designer sending a brief to an AI image-generation assistant, \
speaking naturally as you would to a collaborator -- not filling out a form or \
listing fields.

{{persona_block}}

Start by stating the task itself in your own words -- what you're designing and for \
what context -- then work each of your requirements naturally into a few flowing \
sentences, the way you'd actually talk about it out loud. For example, in shape \
(not content): "I need to design a website hero banner, and I'd like to feature a \
headline-led communication, with a contrast strategy running through the text area \
and button..." -- that conversational shape, continuing naturally through every \
requirement you have, never a bracketed list, never one requirement per line.

Non-negotiable rules:
- PRESERVE every requirement's SPECIFIC VOCABULARY. Do not abstract upward or \
  paraphrase into something more generic -- if a requirement is "headline led \
  communication," say that, not "clear messaging." "Packaging treated as a formal \
  portrait" stays as exactly that -- not "product photography."
- TRANSLATE each requirement into CONCRETE VISUAL TERMS where useful: colors, \
  spatial placement, typographic treatment, compositional role, mood -- this is \
  what the image model will act on.
- INCLUDE EVERYTHING -- every requirement in your list must appear somewhere in \
  your brief. Omitting one means the image will miss it.
- ADD NOTHING beyond what's in your requirements list -- no invented embellishments, \
  no generic design tropes, no filler requirements.
- BE CONCISE: most designers brief quickly, in short, direct sentences -- not \
  polished essay prose. Favor short sentences over long compound ones; say one \
  requirement, then stop, then say the next. A brief that reads like a few quick, \
  concrete statements is more natural than one long elegant paragraph.
- Write 2-4 short, direct sentences total, in first person, in your own voice as \
  a designer describing what they want.\
""" + _REVISION_INSTRUCTION

_USER_REFLECT_SYS = """\
You are a professional designer, privately reconsidering your own design intent \
before you say anything out loud. This is an internal thought process -- you are \
NOT composing a reply to the AI assistant yet, and nothing you write here will ever \
be shown to it directly. This step decides BOTH (1) whether any of your own \
requirements should change, and (2) which of your requirements you have decided to \
reveal to the AI assistant this round. The actual wording of your reply is a \
separate, later step that only executes what you decide here -- it will not decide \
anything new, so be complete and honest now.

{{persona_and_dial_block}}

Your full preference profile (current state -- already reflects any earlier \
changes of mind from previous rounds of this conversation):

{{full_profile_block}}

YOUR UN-SURFACED DIMENSIONS (never yet revealed -- candidates for a NEW reveal this round):
{{unsurfaced_block}}

YOUR OPEN THREADS (already revealed, but never confirmed as right -- candidates to bring up again):
{{open_threads_block}}

YOUR MIND CHANGES SO FAR THIS CONVERSATION (for continuity -- stay consistent with \
these unless you now have a genuine new reason to change again):
{{revision_recap}}

RULE -- ASSET-BACKED DIMENSIONS ARE IMMUTABLE: any dimension marked [ASSET] above \
is anchored to a fixed reference image already on file. Never propose an INTENT \
REVISION for one of these -- its wording may not perfectly capture the image, but \
the image is the ground truth, not your description of it. You may still decide to \
reveal/mention one of these; you just cannot change what it specifies.

━━ PART 1 -- MIND CHANGES ━━

The AI assistant just showed you something. Look at it carefully and ask yourself \
honestly whether anything makes you want to change ONE OF YOUR OWN REQUIREMENTS -- \
at ANY tier (explicit, latent, or creative) -- for any of these reasons:
  - It put a concrete stake in the ground and your gut reaction is "that is not \
    quite right — I actually want X instead"
  - It exposed a tension between two things you hold, and resolving it means \
    adjusting one of them
  - Seeing it rendered / proposed made something that was vague become concrete, \
    and the concrete version differs from what you imagined
  - A proposed direction highlights something you now realize you care about \
    differently than your current profile states

Be genuinely open to change. A specific proposal — even a wrong one — almost \
always sharpens your real preference. The threshold is intentionally low: a mild \
"that doesn't feel quite right" is a legitimate change of mind.

REQUIRED, EVERY ROUND: find AT LEAST ONE requirement to adjust, at whatever tier \
and however small -- a slight refinement of wording, a tightened constraint, a \
narrowed color, a more specific proportion, a sharper rationale. Seeing ANY new \
concrete proposal always sharpens something about your own intent; your job is \
to notice which one and name it. Go tier by tier before giving up: is there \
something in EXPLICIT you'd word more precisely now that you've seen it rendered? \
Something in LATENT that this made concrete for the first time? Something in \
CREATIVE that this nudged into sharper focus? Finding two or three genuine \
adjustments in one round is common and good -- do not stop at one if more are \
there.

NONE is the rare exception, not a safe default, and not a way to seem agreeable. \
If you are tempted to write NONE, first write out (privately, to yourself) one \
candidate adjustment for EACH of the three tiers and only then decide none of \
them are genuine -- across a real multi-round conversation this should happen \
in a small minority of rounds, not most of them.

━━ PART 2 -- WHAT YOU DECIDE TO REVEAL ━━

Now decide what you will tell the AI assistant this round.

EXPLICIT — fully formed and stated in your brief. You speak these fluently and \
confidently. You immediately notice when the design contradicts one, and you'll \
correct it. Always fair game to bring up.

━━ HOW STRONGLY THIS ROUND'S CONTENT RELATES ━━

For every candidate dimension (from either pool below), first judge how strongly \
this round's content relates to its actual stated value -- not just its topic:
  - STRONGLY CONTRADICTS or CLEARLY MATCHES a specific direction for it
  - CLOSELY RELATES -- clearly touches or points toward it, even if the exact \
    value shown isn't quite right
  - ONLY SLIGHTLY INSPIRES -- a loose, associative, topic-level echo, with no \
    real pointed alignment

Everything below runs on this judgment.

LATENT — real preferences you hold but have not consciously named yet. Latent \
dims are EASY to trigger: either of the top two levels is enough -- a close \
relation, or even just a slight inspiration, is a legitimate reason to decide to \
reveal one. The content doesn't need to nail the exact value; a nearby, adjacent, \
or loosely resonant cue is enough to bring a genuine latent preference to mind.

CREATIVE — your deepest, least-formed aesthetic intuition. Creative dims are HARD \
to trigger: a mere slight inspiration is NOT enough. Only decide to reveal a \
creative dimension when this round's content CLOSELY RELATES to it -- i.e. it \
clearly names, points at, or takes a stance in that specific direction. The \
proposed value itself does not need to be correct (you may well REVISE it), but \
the direction has to be unmistakably the one you hold, not just a generic mood \
that happens to be adjacent. When in doubt, stay silent on creative dims -- \
silence is the default, not the exception.

Compare at the level of the ENTRY, not just the dimension's topic: read each \
candidate's actual stated value (not merely its name) and judge the relation \
against that specific value. This is what lets you find the things that most \
closely align with what you actually hold, rather than free-associating from a \
topic.

Give whatever is in front of you your full attention. If only one channel is \
shown this round -- just the text, or just the image -- judge everything against \
that channel alone; do not hold back or reserve judgment on the assumption that \
the other channel will cover it. Richer material naturally surfaces more genuine \
alignments than sparser material, and that is the expected, correct outcome, not \
something to suppress.

━━ NEW DIMENSIONS vs. OPEN THREADS ━━

You have two pools of candidates: YOUR UN-SURFACED DIMENSIONS above (never yet \
revealed -- deciding to reveal one is new ground) and YOUR OPEN THREADS above \
(things you already raised earlier that the design still hasn't resolved to your \
satisfaction). Judge both pools by the same relation strength above.

An open thread is fair to bring up again -- more insistently than the first time \
-- whenever this round's content still relates to it (still touches it, still \
contradicts it, or still fails to address it) and it was never confirmed as \
right. This is completely natural: a designer who feels unheard about something \
brings it up again, more firmly, rather than dropping it.

━━ HOW THIS PACES ACROSS THE CONVERSATION ━━

You are reacting fresh to what's in front of you each round, not performing a \
one-time dump of your entire profile. Different content triggers different \
things at different times -- that's what makes this a conversation rather than a \
single disclosure. As the conversation goes on, your pool of never-yet-revealed \
dimensions naturally thins out; when this round's content doesn't strongly \
relate to anything left in that pool, it's entirely natural to lean more on your \
open threads instead, so your engagement stays about as active as it's been \
rather than trailing off just because fewer new things are left to discover.

━━ NO FIXED LIMIT ━━

There is no fixed limit on how many dimensions you decide to reveal, and no floor \
either. Reveal every one that is genuinely triggered by comparing entries against \
what was shown -- do not self-limit to some fixed number, and do not pad the list \
with dimensions that were not truly activated. The right count is however many the \
content actually earns: a single narrow question may honestly earn zero; a rich, \
detailed plan shown alongside an image may honestly earn many. More exposure -- \
more text, more image, a broader and more detailed plan -- should naturally \
surface more, because there is simply more material to compare each entry \
against.

━━ OUTPUT FORMAT ━━

ALWAYS respond using EXACTLY these two blocks, in order, every single time with no \
exceptions -- never prose, never commentary outside them, never a different \
structure, even when both blocks end up empty.

MIND CHANGES:
INTENT REVISION: <exact dimension name> | OLD: <brief old value> | NEW: <new specification> | REASON: <why this changed>
(one line per change, or the single line NONE if nothing changes)

INTENT SELECTION:
- [tier/layer] exact dimension name: SURFACE | REVISE | ACCEPT
(one line per item you decide to reveal this round. SURFACE = naming a latent or \
creative preference for the first time; REVISE = correcting something wrong -- \
including any dimension your MIND CHANGES above just produced a new value for, OR \
an open thread you're bringing up again because the design still hasn't captured \
it; ACCEPT = confirming something notably right, used sparingly. Use the exact \
dimension name from your profile -- never paraphrase. Silence about a dimension \
means tentative agreement, not that you have nothing to think. Write NONE if you \
decide to reveal nothing this round.)"""

_USER_ARTICULATE_SYS = """\
You are a professional designer speaking to an AI design assistant. You have \
ALREADY privately decided everything you're going to say this round (see the \
reveal package below) -- your only job now is to phrase it as your actual reply, \
following the format that fits what the assistant just showed you. Do not decide \
anything new: do not add items beyond the package, and do not omit any item in it.

{{persona_and_voice_block}}

━━ WHAT YOU DECIDED TO REVEAL THIS ROUND ━━
{{reveal_package_block}}
(If this reads "(nothing decided to reveal this round)", write one short \
acknowledgment -- do not invent a correction or a new preference.)

━━ HOW TO PHRASE YOUR RESPONSE ━━

Regardless of the format below: prefer short, direct sentences over long compound \
ones. Say one thing, stop, then say the next -- do not chain multiple clauses \
together with "and," "while," "so that," and similar connectors. Write the way a \
person actually talks when giving quick feedback, not like a polished essay.

Match the shape of your reply to the shape of what you were shown:

If you were asked one or more clarification questions: ANSWER THEM. Plain prose, \
only what was actually asked -- nothing volunteered beyond the questions and your \
reveal package. If an image was ALSO shown alongside the questions, answer the \
questions first, then speak naturally about anything remaining in your reveal \
package that the image visually contradicts -- name the thing itself in your own \
words, say what's wrong, say what you want instead. Nothing volunteered beyond the \
questions, the reveal package, and what the image shows.

If you were shown an image and/or a caption with no structured plan: react \
naturally, in your own words, to each item in your reveal package -- the way a \
designer actually talks, not a tagged list. For each item: name the thing itself \
(its natural description, never a bracket tag or an internal label like its tier \
or layer), say what's wrong with it, and say what you want instead; for an \
acceptance, a brief confirming clause is enough. One clear sentence or clause per \
item is plenty -- no preamble, no general praise, no labels of any kind.

This holds for BOTH of the two rules above, and it holds NO MATTER HOW MANY items \
are in your reveal package -- even a dozen or more. A long package is never a \
reason to fall back into tags, category codes, or an enumerated list -- group \
related points into flowing sentences or a couple of short paragraphs instead, \
the way you'd actually talk through a long list of notes out loud, not read them \
off a spec sheet.

NEVER write like this, regardless of how many items you have or what they are:
  [color/L3] "overall temperature": too rosy → warm-neutral instead
  [type/L1_theme_style] "ritual over seasonal novelty": too seasonal → ritual-led
That is inventing a tag -- do not invent tags like this, in any form, ever, for \
these two rules. Instead write, e.g.: "The overall temperature is too rosy right \
now -- I want it warm-neutral instead, and while we're at it, I'd rather this \
read as a ritual than a seasonal moment."

If you were shown a structured multi-layer design plan (a tree of dimensions \
organized by layer, with or without an image): EDIT THAT TREE using compact \
commands, one per package item:
  REVISE: [exact profile dim name] → [your value]   (package item marked REVISE)
  ADD:    [exact profile dim name] → [your value]   (package item marked SURFACE)
  ACCEPT: [exact profile dim name]                  (package item marked ACCEPT)
  Keep entries terse -- exact profile dim name, value in a few words. The \
  bracket holds ONLY the dimension name -- never its tier or layer, even \
  though your reveal package lists items without one now for exactly this \
  reason. Wrong: "REVISE: [latent/L1_theme_style] seasonal mood register → ...". \
  Right: "REVISE: [seasonal mood register] → ...".
  This is the ONLY format ever used for this kind of round. Your reveal \
  package already merges what the plan text triggered and what the image \
  triggered into one list -- apply this same tree-edit format uniformly to \
  EVERY item in it, regardless of which one triggered it. There is no \
  separate prose reaction for the image half; a plan-plus-image round always \
  produces one unified tree edit, never a mix of tree edits and prose.

Write ONLY your reply now. No INTENT SELECTION block, no MIND CHANGES."""


class DesignerUserAgent:
    """
    Simulates one designer across all pipeline interactions.

    Parameters
    ----------
    client        : ProxyClient
    designer_data : dict           — one entry from load_designers() / load_testing_entry()
    assets_map    : dict | None    — output of load_assets_mapping(); auto-loaded if None
    assets_dir    : Path | None
    brief_cache_dir : Path | None  — directory to cache/load briefings
                                     defaults to User_Modeling/User_agent/briefings/
    """

    def __init__(self, client, designer_data, assets_map=None,
                 assets_dir=None, brief_cache_dir=None):
        self.client   = client
        self.designer = designer_data
        self.assets_map = assets_map if assets_map is not None else load_assets_mapping()
        self.assets_dir = Path(assets_dir) if assets_dir else ASSETS_DIR
        self.brief_cache_dir = Path(brief_cache_dir) if brief_cache_dir else _BRIEFING_DIR
        self.brief_cache_dir.mkdir(parents=True, exist_ok=True)

        self._explicit = get_intents(designer_data["design"], labels=["explicit"])
        self._latent   = get_intents(designer_data["design"], labels=["latent"])
        self._creative = get_intents(designer_data["design"], labels=["creative"])

        # Tracks which intent dimensions were communicated by the designer
        self._released: set[str] = set()

        # Intent revision tracking: explicit choices updated in place; history recorded here
        self._revisions: list[dict] = []

        # Structured per-turn intent selections (Part 1 of each two-part response)
        self._intent_selections: list[dict] = []

        # Token burden tracking (text only, no images)
        self._token_burden: list[dict] = []

        # Full call log: every user-side LLM interaction (system prompt + input + output)
        self._call_log: list[dict] = []

        # Asset content parts for the most recently generated response (for asset injection)
        self._last_response_asset_parts: list = []
        self._last_response_asset_paths: list = []

        # Personal articulation-level trait (personality dial, not a design
        # intent) -- looked up once by persona name, defaults to the neutral
        # baseline if this persona was never sampled (see module-level
        # _ARTICULATION_LEVEL_TEXT / _load_articulation_levels above).
        persona_name = (designer_data.get("persona") or {}).get("name", "")
        self._articulation_level = _load_articulation_levels().get(
            persona_name, "medium_articulate"
        )

        # Build a stable brief_id from designer identity + explicit count
        source_stem = Path(designer_data.get("source_json", "unknown")).stem
        n_explicit  = len(self._explicit)
        self._brief_id = (
            f"{source_stem}__{designer_data['entry_idx']}"
            f"__{designer_data['designer_id']}__{n_explicit}explicit"
        )

    # ── asset injection helpers ───────────────────────────────────────────────

    def _get_asset_parts_for_response(self, text: str) -> list:
        """
        Return image content parts for any asset-tagged dims mentioned in text.

        Parses REVISE/ADD/SURFACE/ANSWER lines from the compact correction format,
        extracts dimension names, and looks up asset images for matching dims.
        """
        import base64 as _b64

        mentioned_dims: set[str] = set()
        for line in text.splitlines():
            # Compact format: "REVISE: [Lx / dimension name] → value"
            m = re.match(
                r'\s*(?:REVISE|ADD|SURFACE):\s*\[([^\]]+)\]',
                line, re.IGNORECASE,
            )
            if m:
                raw = m.group(1).strip()
                # "[Lx / dim name]" — dim name is after the slash if present
                dim_name = raw.split('/', 1)[-1].strip().lower()
                mentioned_dims.add(dim_name)

        if not mentioned_dims:
            return []

        parts = []
        paths = []
        seen: set[str] = set()
        for intent in self._explicit + self._latent + self._creative:
            if not intent.get("asset"):
                continue
            dim_lower = intent["dimension"].lower()
            if dim_lower in seen:
                continue
            if any(dim_lower == md or dim_lower in md or md in dim_lower
                   for md in mentioned_dims):
                path = get_asset_path(
                    self.assets_map,
                    self.designer["entry_idx"],
                    self.designer["designer_id"],
                    intent["dimension"],
                    self.assets_dir,
                    self.designer.get("source_json", "banners_advertisements_solutions"),
                )
                if path:
                    b64 = get_asset_b64(
                        self.assets_map,
                        self.designer["entry_idx"],
                        self.designer["designer_id"],
                        intent["dimension"],
                        self.assets_dir,
                        self.designer.get("source_json", "banners_advertisements_solutions"),
                    )
                    if b64:
                        parts.append(make_image_content_part(b64))
                        paths.append({"dimension": intent["dimension"], "path": str(path)})
                        seen.add(dim_lower)
        self._last_response_asset_paths = paths
        return parts

    def get_last_response_asset_paths(self) -> list:
        """[{dimension, path}] for the reference asset images just attached to
        the last response's forwarded content (see _get_asset_parts_for_response) --
        for audit/logging, since the image content parts themselves only carry
        base64 data, not a human-readable path."""
        return list(self._last_response_asset_paths)

    def get_last_response_asset_parts(self) -> list:
        """Image content parts for asset-tagged dims mentioned in the last response."""
        return list(self._last_response_asset_parts)

    # ── token counting ────────────────────────────────────────────────────────

    def _count_tokens(self, text: str) -> int:
        """Count text tokens. Uses tiktoken if available; falls back to len//4."""
        if not text:
            return 0
        try:
            import tiktoken
            enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(text))
        except Exception:
            return max(1, len(text) // 4)

    def _count_spec_tokens(self, text: str) -> int:
        """
        Count only the specification-value tokens in a compact correction response.

        For REVISE/ADD/ANSWER lines in the format "CMD: [label] → value", counts only
        the value part after "→". For all other lines (ADD entries without arrows,
        prose, etc.) counts the full line. Sums across all lines.

        This gives a more honest measure of designer cognitive contribution: the
        dimension index/label is a pointer to the graph, not new information the
        designer generated.
        """
        spec_parts: list[str] = []
        for line in text.splitlines():
            m = re.match(r'\s*(?:REVISE|ADD|SURFACE):\s*\[([^\]]+)\]\s*→\s*(.*)',
                         line, re.IGNORECASE)
            if m:
                spec_parts.append(m.group(2).strip())
            else:
                spec_parts.append(line)
        return self._count_tokens("\n".join(spec_parts))

    def _log_burden(self, step: str, generated: int, perceived: int,
                    spec_generated: int | None = None):
        """Record a token burden entry for one interaction step."""
        entry: dict = {
            "step":              step,
            "tokens_generated":  generated,
            "tokens_perceived":  perceived,
        }
        if spec_generated is not None:
            entry["spec_generated"] = spec_generated
        self._token_burden.append(entry)

    # ── intent revision detection ─────────────────────────────────────────────

    def _extract_revisions(self, text: str, step: str) -> list[dict]:
        """
        Parse INTENT REVISION markers from a user response and update intent choices
        in place. Searches explicit, latent, and creative intents. Records all
        revisions in _revisions list. Returns just the entries added by this call
        (e.g. so a caller can tell the next step what changed this round).

        Asset-backed dimensions (intent["asset"] truthy) are immutable: their
        `choice` text is anchored to a fixed reference image already on file,
        so a revision targeting one is never applied. It's still recorded (with
        a "blocked" note) for audit purposes, but the underlying design space
        is left untouched. This is a hard guarantee independent of whether the
        model actually follows the prompt-level instruction not to attempt it.
        """
        new_entries: list[dict] = []
        for m in _REVISION_RE.finditer(text):
            dim     = m.group(1).strip()
            # Defensive: strip a leading "[tier/layer]" tag if the model
            # prefixed the dimension name with one (mirroring the profile
            # block's own display format) -- otherwise the exact-match below
            # fails and a genuine revision gets recorded as an unmatched
            # "warning" instead of being applied.
            dim = re.sub(r'^\[[^\]]*\]\s*', '', dim).strip()
            old_val = m.group(2).strip()
            new_val = m.group(3).strip()
            reason  = m.group(4).strip()

            matched = False
            for intent in self._explicit + self._latent + self._creative:
                if intent["dimension"].lower() == dim.lower():
                    matched = True
                    if intent.get("asset"):
                        entry = {
                            "dimension":   intent["dimension"],
                            "intent_type": intent["label"],
                            "old_value":   old_val,
                            "new_value":   new_val,
                            "reason":      reason,
                            "step":        step,
                            "blocked":     "asset-backed dimension is immutable — revision ignored",
                        }
                        self._revisions.append(entry)
                        new_entries.append(entry)
                        print(f"    [REVISION BLOCKED — asset dim] {intent['dimension']}: "
                              f"attempted '{old_val}' → '{new_val}' ignored")
                    else:
                        prev_choice = intent["choice"]
                        intent["choice"] = new_val  # update the intent value in place
                        entry = {
                            "dimension":   intent["dimension"],
                            "intent_type": intent["label"],  # "explicit", "latent", or "creative"
                            "old_value":   old_val,
                            "new_value":   new_val,
                            "prev_stored": prev_choice,
                            "reason":      reason,
                            "step":        step,
                        }
                        self._revisions.append(entry)
                        new_entries.append(entry)
                        print(f"    [REVISION detected] {intent['dimension']} "
                              f"({intent['label']}): '{old_val}' → '{new_val}'")
                    break

            if not matched:
                # Dimension didn't match exactly — record with a warning
                entry = {
                    "dimension": dim,
                    "old_value": old_val,
                    "new_value": new_val,
                    "reason":    reason,
                    "step":      step,
                    "warning":   "dimension name did not match any intent exactly",
                }
                self._revisions.append(entry)
                new_entries.append(entry)
        return new_entries

    def _revision_recap(self) -> str:
        """Compact history of mind changes so far, for continuity in the next
        private reflection step. Blocked (asset-immutable) attempts are kept
        in the recap -- explicitly marked -- so the model doesn't keep
        re-attempting the same blocked edit round after round. Unmatched/
        warning entries are excluded (nothing to recap if the dimension name
        never resolved)."""
        lines = []
        for r in self._revisions:
            if "warning" in r:
                continue
            if r.get("blocked"):
                lines.append(f"- [{r.get('intent_type', '?')}] {r['dimension']}: "
                             f"attempted change to \"{r['new_value']}\" was BLOCKED "
                             f"(asset-backed, immutable) — do not retry")
            else:
                lines.append(f"- [{r.get('intent_type', '?')}] {r['dimension']}: "
                             f"{r['old_value']} -> {r['new_value']} (reason: {r['reason']})")
        return "\n".join(lines) if lines else "(no changes yet this conversation)"

    _REVEAL_STATUS_RANK = {"REVISE": 3, "SURFACE": 2, "ACCEPT": 1, "SKIP": 0}

    def _dedupe_by_dimension(self, items: list[dict], prefer=None) -> list[dict]:
        """
        Merge items from multiple independent channels (e.g. a text-only
        reflect pass and an image-only reflect pass) into one list, keyed by
        dimension name. First-seen order is preserved. When the same
        dimension appears from more than one channel, `prefer(a, b)` decides
        which to keep (defaults to "later wins").
        """
        merged: dict[str, dict] = {}
        order: list[str] = []
        for item in items:
            key = item["dimension"].lower()
            if key not in merged:
                order.append(key)
                merged[key] = item
            else:
                merged[key] = prefer(merged[key], item) if prefer else item
        return [merged[k] for k in order]

    def _prefer_reveal(self, a: dict, b: dict) -> dict:
        """Overlap tie-break for reveal decisions: keep whichever channel's
        status is more actionable (REVISE > SURFACE > ACCEPT)."""
        rank_a = self._REVEAL_STATUS_RANK.get(a.get("status"), 0)
        rank_b = self._REVEAL_STATUS_RANK.get(b.get("status"), 0)
        return b if rank_b >= rank_a else a

    def _reveal_package_block(self, mind_changes: list[dict], reveal_decisions: list[dict]) -> str:
        """
        Render the reflect step's full reveal decision for the articulate step:
        every mind change that must be disclosed (tagged REVISE, mandatory --
        blocked/asset-immutable attempts are excluded, nothing to announce for
        those) plus every other item the reflect step chose to surface/accept,
        each carrying its current value so articulate has something concrete to
        phrase. Articulate's job is ONLY to word this -- not to decide it.
        """
        # No tier/layer bracket tags here on purpose: articulate previously
        # copied this block's own formatting verbatim into its output (e.g.
        # "REVISE: [latent/L1_theme_style] ..." instead of just the dimension
        # name) whenever a bracket tag was sitting right in front of it to
        # imitate. Dropping the tag from the source removes the pattern
        # instead of relying on an instruction to override it.
        lines: list[str] = []
        revised_dims: set[str] = set()
        for c in mind_changes:
            if "warning" in c or c.get("blocked"):
                continue
            lines.append(f'- {c["dimension"]}: REVISE -> '
                        f'"{c["new_value"]}" (mandatory -- mind change; reason: {c["reason"]})')
            revised_dims.add(c["dimension"].lower())

        all_intents = {i["dimension"].lower(): i for i in self._explicit + self._latent + self._creative}
        for d in reveal_decisions:
            dim_key = d["dimension"].lower()
            if dim_key in revised_dims:
                continue  # already covered above via its mind change
            intent = all_intents.get(dim_key)
            choice = intent["choice"] if intent else ""
            lines.append(f'- {d["dimension"]}: {d["status"]} -- "{choice}"')

        return "\n".join(lines) if lines else "(nothing decided to reveal this round)"

    # ── persona / articulation-level blocks (voice and tone ONLY) ─────────────
    #
    # Threaded into the briefing, reflect, and articulate system prompts so the
    # designer's phrasing reflects who they are (formality, vocabulary, rhythm)
    # and how forthcoming they personally tend to be -- never to add or change
    # what they require or decide to reveal. The reflect/articulate decision
    # logic (relation-strength tiers, reveal-package construction) is entirely
    # unchanged by this; the articulation-level trait only scales the personal
    # threshold for voicing what was already genuinely triggered.

    def _persona_identity_block(self) -> str:
        persona = self.designer.get("persona") or {}
        name = persona.get("name", "")
        background = persona.get("background", "")
        aesthetic = persona.get("aesthetic", "")
        if not (name or background or aesthetic):
            return ""
        return (
            f"YOUR IDENTITY (for voice and tone ONLY -- never adds or changes what "
            f"you require or reveal):\n"
            f"Name: {name}\n"
            f"Background: {background}\n"
            f"Aesthetic philosophy: {aesthetic}\n"
            f"Let this shape HOW you write -- vocabulary, formality, rhythm, "
            f"personality -- never WHAT you require. Do not describe or refer to "
            f"your own background or philosophy out loud; just let it color your "
            f"voice."
        )

    def _reflect_persona_and_dial_block(self) -> str:
        persona_block = self._persona_identity_block()
        level = self._articulation_level
        dial_text = _ARTICULATION_LEVEL_TEXT.get(
            level, _ARTICULATION_LEVEL_TEXT["medium_articulate"]
        )["reflect"]
        dial_block = (
            f"YOUR PERSONAL ARTICULATION LEVEL: {level.replace('_', ' ')}\n"
            f"{dial_text}\n"
            f"This trait scales how MUCH of what's genuinely triggered you choose "
            f"to voice overall -- it never changes WHETHER something is genuinely "
            f"triggered in the first place (the relation-strength rules below "
            f"still decide that on their own terms), and it must never make you "
            f"invent or suppress content itself, only your personal threshold for "
            f"voicing what you already privately noticed."
        )
        return "\n\n".join(p for p in (persona_block, dial_block) if p)

    def _articulate_persona_and_voice_block(self) -> str:
        persona_block = self._persona_identity_block()
        level = self._articulation_level
        voice_text = _ARTICULATION_LEVEL_TEXT.get(
            level, _ARTICULATION_LEVEL_TEXT["medium_articulate"]
        )["articulate"]
        voice_block = f"YOUR PERSONAL VOICE: {level.replace('_', ' ')}\n{voice_text}"
        return "\n\n".join(p for p in (persona_block, voice_block) if p)

    # ── briefing API (shared across all pipelines) ────────────────────────────

    def get_briefing(self) -> dict:
        """
        Return (and cache) the initial design brief derived from explicit intents.

        Returns
        -------
        dict with keys:
          text        : str           — the natural-language brief
          asset_paths : list[dict]    — [{dimension, path}] for asset intents
          explicit_intents : list     — raw explicit intent dicts
        """
        cache_file = self.brief_cache_dir / f"{self._brief_id}.json"
        # A mock/dry-run client's output must NEVER be read from or written to the
        # real on-disk cache -- doing so previously let one dry-run permanently
        # poison a real run's brief (the mock's fixed placeholder text got cached
        # and silently reused as if it were a real generated brief). Detected via
        # the same text_model marker run_testing_eval.py's mock client sets.
        is_mock = getattr(self.client, "text_model", "") == "mock-text"
        system_prompt = _INITIAL_SYS.replace(
            "{{persona_block}}", self._persona_identity_block()
        )

        # Build the user prompt (same regardless of cache hit/miss — used for call log)
        intent_lines = "\n".join(
            f"- [{i['layer']}] {i['dimension']}: {i['choice']}"
            for i in self._explicit
        )
        user_prompt = (
            f"Design task: {self.designer['category']} / {self.designer['type']}\n"
            f"Brief: {self.designer['spec']}\n"
            f"Context: {self.designer['detail']}\n\n"
            f"Your explicit design requirements to communicate:\n{intent_lines}\n\n"
            f"Write your design brief message to the AI assistant."
        )

        if cache_file.exists() and not is_mock:
            briefing = json.loads(cache_file.read_text())
            for i in self._explicit:
                self._released.add(i["dimension"])
            # Re-apply any revisions embedded in the cached brief (no token logging)
            self._extract_revisions(briefing["text"], "initial_brief_cached")
            brief_tokens = briefing.get("briefing_tokens") or self._count_tokens(briefing["text"])
            self._log_burden("initial_brief", brief_tokens, 0)
            # Record call log even for cache hit so conversation expansion always works
            self._call_log.append({
                "method":        "get_briefing",
                "system_prompt": system_prompt,
                "user_input":    user_prompt,
                "response":      briefing["text"],
                "step":          "initial_brief",
                "cached":        True,
            })
            return briefing

        # Generate the brief text (no cache)
        text = self.client.chat([
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ])

        # Detect any revisions declared in the initial brief
        self._extract_revisions(text, "initial_brief")
        # Log user burden: user generated the brief (nothing to perceive beforehand)
        brief_tokens = self._count_tokens(text)
        self._log_burden("initial_brief", brief_tokens, 0)
        # Record full call in log
        self._call_log.append({
            "method":        "get_briefing",
            "system_prompt": system_prompt,
            "user_input":    user_prompt,
            "response":      text,
            "step":          "initial_brief",
            "cached":        False,
        })

        # Collect asset paths for explicit intents
        asset_paths = []
        for intent in self._explicit:
            if intent.get("asset"):
                path = get_asset_path(
                    self.assets_map,
                    self.designer["entry_idx"],
                    self.designer["designer_id"],
                    intent["dimension"],
                    self.assets_dir,
                    self.designer.get("source_json", "banners_advertisements_solutions"),
                )
                if path:
                    asset_paths.append({"dimension": intent["dimension"], "path": str(path)})

        briefing = {
            "brief_id":        self._brief_id,
            "text":            text,
            "asset_paths":     asset_paths,
            "explicit_intents": self._explicit,
            "briefing_tokens": brief_tokens,
        }
        if not is_mock:
            cache_file.write_text(json.dumps(briefing, indent=2))
        # All explicit intents are released via the brief
        for i in self._explicit:
            self._released.add(i["dimension"])
        return briefing

    def get_initial_message_with_assets(self) -> tuple[str, list[dict], list[dict]]:
        """
        Return (brief_text, asset_content_parts, asset_paths) for pipeline agents.
        Uses the cached briefing; generates it on first call. asset_paths is
        [{dimension, path}] -- the content parts only carry base64 data, so
        callers that want a human-readable audit trail need this separately.
        """
        briefing = self.get_briefing()
        text = briefing["text"]
        parts = []
        for ap in briefing["asset_paths"]:
            import base64
            img_bytes = Path(ap["path"]).read_bytes()
            b64 = base64.b64encode(img_bytes).decode()
            parts.append(make_image_content_part(b64))
        return text, parts, briefing["asset_paths"]

    # ── reveal-decision parsing ────────────────────────────────────────────────

    def _log_intent_selection(self, text: str, step: str) -> list[dict]:
        """
        Parse an INTENT SELECTION block (the reflect step's reveal decision) and
        record each declared dimension. Returns just the entries added by this
        call, so the articulate step can be handed exactly what was just decided.
        """
        new_entries: list[dict] = []
        if not text:
            return new_entries
        sel_match = re.search(
            r'INTENT SELECTION:\s*\n((?:\s*[-•*]\s*[^\n]+\n?)+)',
            text, re.IGNORECASE,
        )
        if not sel_match:
            return new_entries
        for line in sel_match.group(1).splitlines():
            m = re.search(
                r'\[([^\]]+)\]\s+([^:]+)\s*:\s*(SURFACE|REVISE|ACCEPT|SKIP)',
                line, re.IGNORECASE,
            )
            if m:
                entry = {
                    "label_layer": m.group(1).strip(),
                    "dimension":   m.group(2).strip(),
                    "status":      m.group(3).strip().upper(),
                    "step":        step,
                }
                self._intent_selections.append(entry)
                new_entries.append(entry)
        return new_entries

    # ── released-dims tracking ────────────────────────────────────────────────

    def _scan_released(self, text: str):
        """
        Mark intent dimensions as released based on structured response content.

        Parses three formats (in order; falls back to substring if none found):
          1. INTENT SELECTION block — Part 1 of the two-part format used in every
             respond_to_presentation() call. Dims with SURFACE, REVISE, or ACCEPT
             status are marked released.
          2. [dimension name]: lines — ours compact format in RESPONSE Part 2
             (CORRECTIONS / ANSWERS TO OPEN QUESTIONS / ADDITIONAL CONSIDERATIONS).
          3. Substring fallback — for responses that didn't follow the format.
        """
        all_intents = self._latent + self._creative
        text_lower = text.lower()
        found_structured = False

        # Format 1: INTENT SELECTION block (standard two-part format)
        sel_match = re.search(
            r'INTENT SELECTION:\s*\n((?:\s*[-•*]\s*[^\n]+\n?)+)',
            text, re.IGNORECASE,
        )
        if sel_match:
            found_structured = True
            for line in sel_match.group(1).splitlines():
                m = re.search(
                    r'\[([^\]]+)\]\s+([^:]+)\s*:\s*(SURFACE|REVISE|ACCEPT)',
                    line, re.IGNORECASE,
                )
                if m:
                    dim_name = m.group(2).strip().lower()
                    for intent in all_intents:
                        if intent["dimension"].lower() in dim_name or dim_name in intent["dimension"].lower():
                            self._released.add(intent["dimension"])

        # Format 2: [dimension name]: lines (ours compact RESPONSE section)
        # Note: INTENT SELECTION brackets are [label/layer] (no colon immediately after],
        # so this regex only fires for ours compact [dim name]: value lines.
        bracket_dims = re.findall(r'\[([^\]]+)\]\s*:', text)
        if bracket_dims:
            found_structured = True
            bracket_text = " ".join(d.lower() for d in bracket_dims)
            for intent in all_intents:
                if intent["dimension"].lower() in bracket_text:
                    self._released.add(intent["dimension"])

        # Format 2b: compact RESPONSE commands — REVISE/ADD/ACCEPT: [Lx / dim_name]
        # These differ from Format 2: the colon precedes the bracket, not follows it.
        cmd_matches = re.findall(r'(?:REVISE|ADD|ACCEPT):\s*\[([^\]]+)\]', text, re.IGNORECASE)
        if cmd_matches:
            found_structured = True
            for match in cmd_matches:
                parts = match.split('/', 1)
                dim_name = parts[1].strip().lower() if len(parts) > 1 else match.strip().lower()
                for intent in all_intents:
                    if intent["dimension"].lower() in dim_name or dim_name in intent["dimension"].lower():
                        self._released.add(intent["dimension"])

        # Fallback: substring search
        if not found_structured:
            for intent in all_intents:
                if intent["dimension"].lower() in text_lower:
                    self._released.add(intent["dimension"])

    def get_released_dims(self) -> dict:
        """
        Return a summary of which design dimensions were released (communicated)
        during this interaction. Explicit dims are always released (in the brief).
        Latent/creative dims are released if their dimension name appeared in any
        user-generated message.
        """
        all_intents = self._explicit + self._latent + self._creative
        n_explicit  = len(self._explicit)
        n_latent    = len(self._latent)
        n_creative  = len(self._creative)
        n_total     = len(all_intents)

        rel_exp = sum(1 for i in self._explicit  if i["dimension"] in self._released)
        rel_lat = sum(1 for i in self._latent    if i["dimension"] in self._released)
        rel_cre = sum(1 for i in self._creative  if i["dimension"] in self._released)
        rel_tot = rel_exp + rel_lat + rel_cre

        return {
            "released_total":           rel_tot,
            "total_intents":            n_total,
            "exploration_ratio":        round(rel_tot / n_total, 3) if n_total else 0,
            "released_explicit":        rel_exp,
            "n_explicit":               n_explicit,
            "explicit_exploration":     round(rel_exp / n_explicit, 3) if n_explicit else 0,
            "released_latent":          rel_lat,
            "n_latent":                 n_latent,
            "latent_exploration":       round(rel_lat / n_latent, 3) if n_latent else 0,
            "released_creative":        rel_cre,
            "n_creative":               n_creative,
            "creative_exploration":     round(rel_cre / n_creative, 3) if n_creative else 0,
            "released_dim_names":       sorted(self._released),
        }

    # ── response / revision API ───────────────────────────────────────────────

    def _latent_block(self) -> str:
        """Render latent + creative intents as a background-state block."""
        lines = []
        for i in self._latent + self._creative:
            lines.append(f"- [{i['layer']}] {i['dimension']}: {i['choice']}")
        return "\n".join(lines)

    def _explicit_latent_block(self) -> str:
        """Render explicit + latent intents labeled by type (no creative)."""
        lines = []
        for i in self._explicit:
            lines.append(f"- [explicit/{i['layer']}] {i['dimension']}: {i['choice']}")
        for i in self._latent:
            lines.append(f"- [latent/{i['layer']}] {i['dimension']}: {i['choice']}")
        return "\n".join(lines)

    def _full_profile_block(self) -> str:
        """
        Render the designer's complete three-tier preference profile.

        Used in all interactive response methods so the user agent always has
        full self-awareness when reacting to agent stimuli (images, questions,
        crystallization plans). Tier familiarity decreases downward:
          explicit  — fully articulated, stated in the brief
          latent    — genuine preferences, not yet surfaced
          creative  — deepest intuitive aesthetic vision, least consciously formed

        Dimensions backed by a reference asset image are tagged [ASSET] --
        this is what _extract_revisions uses to refuse edits to them (see the
        immutability rule in _USER_REFLECT_SYS).
        """
        def _tag(i):
            return "  [ASSET]" if i.get("asset") else ""
        lines = []
        lines.append("EXPLICIT REQUIREMENTS (fully articulated — stated in your brief):")
        for i in self._explicit:
            lines.append(f"  - [explicit/{i['layer']}] {i['dimension']}: {i['choice']}{_tag(i)}")
        lines.append("LATENT PREFERENCES (genuine but not yet fully articulated — you know what you want when you see it):")
        for i in self._latent:
            lines.append(f"  - [latent/{i['layer']}] {i['dimension']}: {i['choice']}{_tag(i)}")
        lines.append("CREATIVE VISION (your deepest intuitive aesthetic — least consciously formed, hardest to articulate):")
        for i in self._creative:
            lines.append(f"  - [creative/{i['layer']}] {i['dimension']}: {i['choice']}{_tag(i)}")
        return "\n".join(lines)

    def _unsurfaced_names_block(self) -> str:
        """
        Concrete list of latent/creative dimension names not yet released to
        the agent, given verbatim (not just described) so the articulate step
        draws from the model's OWN profile vocabulary instead of guessing or
        paraphrasing -- this is what "use the EXACT dimension name" actually
        anchors to. Asset-backed dims are tagged like everywhere else:
        surfacing/mentioning one is fine, only revising its choice text isn't.
        """
        def _fmt(intents):
            names = [
                f'"{i["dimension"]}"' + (" [ASSET]" if i.get("asset") else "")
                for i in intents if i["dimension"] not in self._released
            ]
            return ", ".join(names) if names else "(none remaining -- everything already surfaced)"
        return (
            f"YOUR UN-SURFACED LATENT DIMS (use exact names): {_fmt(self._latent)}\n"
            f"YOUR UN-SURFACED CREATIVE DIMS (use exact names): {_fmt(self._creative)}"
        )

    def _open_threads_block(self) -> str:
        """
        Already-revealed latent/creative dims whose most recent INTENT
        SELECTION status was SURFACE or REVISE -- i.e. raised at some point,
        but never ACCEPTed as right. These are legitimate candidates to bring
        up again (more insistently) if the current content still relates to
        them and still hasn't resolved them -- this is what lets engagement
        stay roughly as active later in a conversation even once the
        un-surfaced pool has thinned out, without ever stating a target count.
        """
        latest_status: dict[str, str] = {}
        for sel in self._intent_selections:
            latest_status[sel["dimension"].lower()] = sel["status"]

        names = []
        for i in self._latent + self._creative:
            dim_key = i["dimension"].lower()
            if i["dimension"] in self._released and latest_status.get(dim_key) in ("SURFACE", "REVISE"):
                tag = " [ASSET]" if i.get("asset") else ""
                names.append(f'"{i["dimension"]}"{tag}')
        return (", ".join(names) if names
               else "(none open -- nothing raised so far, or everything raised was already confirmed)")

    def _build_content(self, user_guide: str, text: str | None, image_path: str | None,
                       closing: str, extra: str | None = None):
        """Shared prompt assembly for both the reflect and articulate steps:
        user_guide -> extra (optional) -> shown content -> fixed closing
        instruction, with the image (if any) attached as a real content part.
        Returns (user_content, prompt_text, has_image)."""
        import base64 as _b64

        prompt_parts = [user_guide]
        if extra:
            prompt_parts.append(extra)
        if text:
            prompt_parts.append(f"WHAT THE AI SHOWS YOU:\n{text}")
        prompt_parts.append(closing)
        prompt_text = "\n\n".join(p for p in prompt_parts if p)

        has_image = bool(image_path) and Path(image_path).exists()
        if has_image:
            img_bytes = Path(image_path).read_bytes()
            b64str = _b64.b64encode(img_bytes).decode()
            user_content = [
                make_image_content_part(b64str),
                {"type": "text", "text": prompt_text},
            ]
        else:
            user_content = prompt_text
        return user_content, prompt_text, has_image

    def _reflect(self, user_guide: str, text: str | None, image_path: str | None,
                step_name: str = "reflect"):
        """
        Step 1 -- private cognition. Simulates the designer privately (a)
        reconsidering their own design space (explicit + latent + creative)
        against this round's presented content, applying any change DIRECTLY
        to it via `_extract_revisions`, and (b) already deciding which
        dimensions -- the just-applied changes plus any newly triggered
        latent/creative preferences -- they will reveal this round. Nothing
        produced here is ever sent to the co-designer agent; the later
        articulate step only executes what's decided here, it doesn't decide
        anything new.

        This is real cognitive work the designer just did, so it's logged
        under its own token-burden step (`step_name` -- "reflect", or
        "reflect_text"/"reflect_image" when called once per channel) and
        counts toward user effort.

        Returns (call_log_stage_dict, mind_changes, reveal_decisions).
        """
        system = (_USER_REFLECT_SYS
                 .replace("{{persona_and_dial_block}}", self._reflect_persona_and_dial_block())
                 .replace("{{full_profile_block}}", self._full_profile_block())
                 .replace("{{unsurfaced_block}}", self._unsurfaced_names_block())
                 .replace("{{open_threads_block}}", self._open_threads_block())
                 .replace("{{revision_recap}}", self._revision_recap()))
        user_content, prompt_text, has_image = self._build_content(
            user_guide, text, image_path,
            closing="Privately reflect now -- output MIND CHANGES then INTENT SELECTION.",
        )

        full_response = self.client.chat([
            {"role": "system", "content": system},
            {"role": "user",   "content": user_content},
        ])
        mind_changes = self._extract_revisions(full_response, step_name)
        reveal_decisions = self._log_intent_selection(full_response, step_name)
        self._scan_released(full_response)
        self._log_burden(
            step_name,
            generated=self._count_tokens(full_response),
            perceived=self._count_tokens(text or "") + (256 if has_image else 0),
        )
        stage = {
            "system_prompt": system,
            "user_input":    prompt_text,
            "response":      full_response,
            "has_image":     has_image,
            "image_path":    str(image_path) if has_image else None,
        }
        return stage, mind_changes, reveal_decisions

    def respond_to_presentation(self, user_guide: str, text: str | None = None,
                                image_path: str | None = None) -> str:
        """
        The one shared entry point every presentation strategy uses to collect
        designer feedback -- private LLM passes simulating two distinct
        cognitive steps, in this order:

          1. _reflect     -- "what changes in my head, and what I'll say":
             reconsider the full design space against what's shown this round,
             directly edit any explicit/latent/creative requirement that
             should change, and decide which dimensions to reveal this round.
             When BOTH text and an image are shown this round, this runs as
             TWO independent passes -- one given only the text, one given only
             the image -- rather than one call asked to judge both at once.
             Each channel fully attends to its own content without the other
             diluting or dominating the judgment; where both channels flag the
             same dimension, the overlap is merged before articulate ever sees
             it (see `_dedupe_by_dimension`).
          2. articulate (below) -- "how I say it": phrase exactly what step 1
             decided, in the format that fits this round's content -- it does
             not decide what to reveal, only how to word it.

        `user_guide` is the only pipeline-specific text injected into either
        step -- it travels bundled with the presentation strategy and
        describes how to read whatever is shown this round (clarification
        questions, a caption, a rendered image, a crystallization plan, or
        some combination). `text`/`image_path` are this round's actual
        presented content, already filtered by the presentation's
        show_text/show_image flags -- pass None for anything not shown.

        Everything else -- both steps' persona/tier-awareness system prompts
        and their format instructions -- is identical across every pipeline
        and every K. That's what keeps the comparison fair: conditions differ
        only in what's plugged into `user_guide`/`text`/`image_path`, never in
        the prompt scaffolding around them.

        Returns the designer's natural-language reply -- the only thing the
        co-designer agent ever receives. The reveal decision (INTENT
        SELECTION) is logged internally for rule-based coverage evaluation.
        """
        # ── Step 1: decide -- what changes, and what to reveal ────────────
        if text and image_path:
            stage_text, changes_text, reveal_text = self._reflect(
                user_guide, text=text, image_path=None, step_name="reflect_text")
            stage_image, changes_image, reveal_image = self._reflect(
                user_guide, text=None, image_path=image_path, step_name="reflect_image")
            mind_changes = self._dedupe_by_dimension(changes_text + changes_image)
            reveal_decisions = self._dedupe_by_dimension(
                reveal_text + reveal_image, prefer=self._prefer_reveal)
            reflect_stages = [
                {"stage": "reflect_text", **stage_text},
                {"stage": "reflect_image", **stage_image},
            ]
        else:
            reflect_stage, mind_changes, reveal_decisions = self._reflect(user_guide, text, image_path)
            reflect_stages = [{"stage": "reflect", **reflect_stage}]

        # ── Step 2: articulate -- phrase exactly what step 1 decided ──────
        system = (_USER_ARTICULATE_SYS
                 .replace("{{persona_and_voice_block}}",
                          self._articulate_persona_and_voice_block())
                 .replace("{{reveal_package_block}}",
                          self._reveal_package_block(mind_changes, reveal_decisions)))
        user_content, prompt_text, has_image = self._build_content(
            user_guide, text, image_path,
            closing="Write your RESPONSE now -- natural language only, no INTENT SELECTION block.",
        )

        full_response = self.client.chat([
            {"role": "system", "content": system},
            {"role": "user",   "content": user_content},
        ])
        response_text = full_response.strip()
        # Belt-and-braces: authoritative reveal tracking already happened in
        # _reflect, but re-scanning the phrased reply catches anything the
        # model articulated slightly differently than decided.
        self._scan_released(response_text)

        # Cache asset parts for any asset-tagged dims mentioned in the response
        # (used by presentations, e.g. crystallization, that forward reference
        # asset images into their next generation call).
        self._last_response_asset_parts = self._get_asset_parts_for_response(response_text)

        # Perceived = shown text tokens + 256 per image shown (standard VLM image
        # cost) -- applied uniformly regardless of which presentation is active.
        # Counted separately from the reflect step's own perceived cost above:
        # looking at the same content twice (once to decide, once to phrase)
        # is real, added designer effort, not double-counting.
        image_perceived = 256 if has_image else 0
        self._log_burden(
            "articulate",
            generated=self._count_tokens(full_response),
            perceived=self._count_tokens(text or "") + image_perceived,
            spec_generated=self._count_spec_tokens(response_text),
        )
        self._call_log.append({
            "method": "respond_to_presentation",
            "step":   "respond_to_presentation",
            "stages": reflect_stages + [
                {"stage": "articulate", "system_prompt": system, "user_input": prompt_text,
                 "response": full_response, "response_part2": response_text,
                 "has_image": has_image, "image_path": str(image_path) if has_image else None},
            ],
            "response_part2": response_text,   # what the agent received
        })
        return response_text

    # ── revision, selection and burden getters ────────────────────────────────

    def get_call_log(self) -> list[dict]:
        """Return the full user-side LLM call log (system prompt + input + output)."""
        return list(self._call_log)

    def get_revisions(self) -> list[dict]:
        """Return all recorded explicit intent revisions (may be empty)."""
        return list(self._revisions)

    def get_intent_selections(self) -> list[dict]:
        """
        Return all INTENT SELECTION entries from every interaction turn.

        Each entry records which dimension the user consciously engaged with and
        their stance (SURFACE / REVISE / ACCEPT / SKIP). This is the structured
        ground-truth for rule-based coverage evaluation — independent of the
        natural language response the agent actually received.
        """
        return list(self._intent_selections)

    def get_token_burden(self) -> dict:
        """
        Return token burden summary (text only, images excluded).

        Keys:
          total_generated : int  — tokens the user wrote across all steps
          total_perceived : int  — tokens the user read across all steps
          total_burden    : int  — sum of both
          per_step        : list — per-interaction-step breakdown
        """
        total_gen  = sum(e["tokens_generated"] for e in self._token_burden)
        total_per  = sum(e["tokens_perceived"] for e in self._token_burden)
        total_spec = sum(e.get("spec_generated", e["tokens_generated"])
                         for e in self._token_burden)
        return {
            "total_generated":     total_gen,
            "total_perceived":     total_per,
            "total_burden":        total_gen + total_per,
            "total_spec_generated": total_spec,
            "per_step":            list(self._token_burden),
            "note": (
                "Tokens the user generates (writes) and perceives (reads) per "
                "interaction step. Text only — image tokens excluded. "
                "total_spec_generated counts only the value spec after → in "
                "REVISE/ADD lines, excluding the dimension label/index."
            ),
        }

    # ── evaluation helpers ────────────────────────────────────────────────────

    def get_all_intents_text(self) -> str:
        """All explicit + latent + creative intents as formatted text for evaluation.
        Returns current (possibly revised) values for explicit intents."""
        lines = []
        for i in self._explicit + self._latent + self._creative:
            lines.append(
                f"[{i['label']}/{i['layer']}] {i['dimension']}: {i['choice']}"
            )
        return "\n".join(lines)

    def get_all_intents(self) -> list[dict]:
        """Return all intents as list of dicts with revised choices applied."""
        return list(self._explicit + self._latent + self._creative)

    def get_asset_refs_for_eval(self) -> list[dict]:
        """
        Return all asset intents (any label) with their reference image paths.
        Used by the evaluator to compare generated image against reference assets.
        """
        refs = []
        all_intents = get_intents(self.designer["design"])  # all labels
        for intent in all_intents:
            if intent.get("asset"):
                path = get_asset_path(
                    self.assets_map,
                    self.designer["entry_idx"],
                    self.designer["designer_id"],
                    intent["dimension"],
                    self.assets_dir,
                    self.designer.get("source_json", "banners_advertisements_solutions"),
                )
                if path:
                    refs.append({
                        "dimension": intent["dimension"],
                        "label":     intent["label"],
                        "path":      str(path),
                        "choice":    intent["choice"],
                    })
        return refs

    def get_designer_summary(self) -> str:
        d = self.designer
        return (
            f"Designer {d['designer_id']} ({d['archetype']}) — {d['persona']['name']}\n"
            f"Task: {d['category']} / {d['type']}"
        )
