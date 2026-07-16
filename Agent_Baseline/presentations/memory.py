"""Shared memory module for multi-round presentations (crystallization,
clarification).

Each round, after resolving, a compact summary is generated covering: the
initial brief, the CURRENT (superseded-on-revision) user preferences, a
description of the latest rendered image (if one exists), this round's
executed changes, the full historical log of mind changes, and any reference
assets mentioned -- replacing the need to re-read the full raw conversation
history every round. This keeps context bounded and gives the co-designer
agent an explicit, auditable memory state that gets embodied as its own turn
in conversation.json (label="memory_summary"), rather than living only as an
internal Python variable.

The memory-update call is multimodal: when a rendered image is available, it
is attached directly so CURRENT VISUAL STATE is grounded in what the image
actually shows, not just what was proposed in text.
"""
from __future__ import annotations

from pathlib import Path

from shared.assets import make_image_content_part
from shared.conversation import make_turn, system_turn

_MEMORY_UPDATE_SYSTEM = """\
You are maintaining a compact working memory for a design-to-image assistant \
across multiple rounds of iteration with a designer. You will be given the \
designer's original brief, your PRIOR memory (if any), everything that \
happened this round, and -- when available -- the latest rendered image \
itself. Produce an UPDATED memory that captures everything a future round \
needs to know -- future rounds will use ONLY this memory, not the raw \
conversation, so nothing important may be silently dropped.

Write your memory in EXACTLY these sections:

INITIAL BRIEF (unchanged, verbatim):
<the original brief text>

CURRENT USER PREFERENCES (up to date only -- one line per dimension):
<one line per requirement/preference on record so far across ALL rounds -- \
explicit requirements first, then revealed latent/creative preferences. For \
any dimension that has been revised at any point, show ONLY its current, \
latest value here -- NEVER keep the original or a previously-superseded \
phrasing as a separate line elsewhere in this section. This section is always \
a clean CURRENT snapshot, never a running log -- that history lives only in \
RECORDED CHANGES OF MIND below.>

CURRENT VISUAL STATE (grounded in the latest rendered image, if provided this round):
<a compact, concrete description of what the most recent image actually \
shows -- composition, color, typography, key elements, layout -- based on \
what you can actually see in the attached image, not merely what was \
proposed in text. If no image is attached this round, carry forward the \
description from the prior memory unchanged; if there has never been an \
image, write "(no image available yet)".>

CHANGES EXECUTED THIS ROUND:
<one line per correction made in the designer's response this round only: \
old value -> new value. Write "(none this round)" if nothing changed this round.>

RECORDED CHANGES OF MIND (full history, never pruned):
<one line per correction the designer has made to something stated before, \
across ALL rounds: old value -> new value (round N). Keep the full history if \
a dimension changed more than once -- do not overwrite earlier changes, \
append to them.>

REFERENCE ASSETS MENTIONED:
<any reference asset images the designer has pointed to, with which dimension \
and what it shows -- or "(none mentioned yet)">

STILL OPEN (not yet confirmed or revealed):
<a short note on what remains unaddressed, so the next round knows where to push>

Merge new information from this round INTO the prior memory -- integrate, \
don't just append. CURRENT USER PREFERENCES and CURRENT VISUAL STATE must \
always reflect the latest state only -- RECORDED CHANGES OF MIND is the only \
section that keeps full history. Keep it complete but compact: this is the \
only thing a future round will see of everything that happened before it."""


def update_memory(client, initial_text: str, prior_memory: str | None, round_idx: int,
                  design_status: str, user_response: str, asset_mentions=None,
                  image_path=None):
    """
    Produce the updated memory text for this round, plus a log_extra entry
    recording the system prompt used (for conversation.json audit).

    `image_path`, if given and it exists on disk, is attached to the call so
    CURRENT VISUAL STATE is grounded in the actual latest rendered image
    rather than left purely textual.

    Returns (memory_text, system_log_entry).
    """
    prior = prior_memory or "(none yet -- this is the first round)"
    assets_note = (
        "\n".join(f"- {a['dimension']}: {a['path']}" for a in asset_mentions)
        if asset_mentions else "(none mentioned this round)"
    )
    has_image = bool(image_path) and Path(image_path).exists()
    prompt = (
        f"ORIGINAL BRIEF:\n{initial_text}\n\n"
        f"PRIOR MEMORY:\n{prior}\n\n"
        f"THIS ROUND ({round_idx}) -- WHAT WAS SHOWN TO THE DESIGNER:\n{design_status}\n\n"
        f"THIS ROUND ({round_idx}) -- DESIGNER'S RESPONSE:\n{user_response}\n\n"
        f"REFERENCE ASSETS MENTIONED THIS ROUND:\n{assets_note}\n\n"
        + ("The latest rendered image is attached -- look at it directly and "
           "update CURRENT VISUAL STATE from what you actually see.\n\n"
           if has_image else "")
        + "Produce the UPDATED memory now."
    )
    if has_image:
        import base64
        b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
        user_content = [make_image_content_part(b64), {"type": "text", "text": prompt}]
    else:
        user_content = prompt

    memory_text = client.chat([
        {"role": "system", "content": _MEMORY_UPDATE_SYSTEM},
        {"role": "user", "content": user_content},
    ])
    log_entry = system_turn(_MEMORY_UPDATE_SYSTEM, round=round_idx, label="memory_update_system")
    return memory_text, log_entry


def memory_turn(memory_text: str, round_idx: int):
    """The memory content itself, embodied as a visible conversation turn."""
    return make_turn("assistant", memory_text, round=round_idx, label="memory_summary")


def extract_text(content) -> str:
    """Pull the plain text out of possibly-list (text + asset image) content."""
    if isinstance(content, list):
        return next((p["text"] for p in content if p.get("type") == "text"), "")
    return content
