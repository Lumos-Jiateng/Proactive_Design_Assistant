"""Multi-turn proactive design crystallization -- text_only / text_and_image variants.

Each round the agent proposes a design hypothesis -- organized across five design
layers -- before any final image is generated. The hypothesis names specific
dimensions, including latent and creative ones the designer has not mentioned, and
commits to bold, opinionated default values for each. The designer only needs to
correct what is wrong; they do not have to fill blank spaces.

Round 1: propose a full hypothesis from the brief across all five layers.
Round 2+: identify which dimensions are locked in vs. still open, and advance the
          hypothesis for open dimensions only.

`show_image=False` (text_only_crystallization): the designer never sees a render
until the final round; an image is produced at K checkpoints purely for evaluation.

`show_image=True` (text_and_image_crystallization): round 1 renders a default
render of the initial hypothesis as a visual anchor; round 2+ reuses the previous
round's resolved image as the anchor, so the designer always corrects against
what they can see.
"""
from pathlib import Path

from shared.conversation import system_turn

from .base import PresentationStrategy, Stimulus
from .memory import update_memory, memory_turn, extract_text

_INITIAL_CRYSTALLIZE_SYSTEM = """\
You are a senior AI design expert. A designer has sent you a brief. Before generating \
anything, propose a complete design hypothesis organized across five design layers. \
Cover everything the designer stated AND make bold, specific assumptions about \
everything they have not yet specified.

Think of this as answering every design question yourself first, then showing your work \
so the designer can correct only what is wrong. Do NOT use vague defaults \
("I'll keep it clean", "neutral background") -- commit to a specific, opinionated \
choice for every dimension and explain briefly why.

For each layer, use this structure:
  CONFIRMED -- dimensions you know for certain from the brief (cite exactly)
  MY HYPOTHESIS -- dimensions not stated: your specific proposed value + one-line rationale.
    Even for dimensions you are uncertain about, commit to one specific default -- the \
    designer will REVISE if it is wrong. Never present A/B/C options.

L0 -- INTENT & COMMUNICATION
What this design is for, who it addresses, what action or feeling it drives, \
what the primary message hierarchy is.

L1 -- THEME & STYLE
Visual mood and aesthetic register, typographic character and pairing, \
color palette and tonal discipline, overall sensory quality.

L2 -- CORE ELEMENTS
What is physically present in the design: imagery treatment, product or hero \
element, headline and copy, CTA, supporting elements, background field.

L4 -- LAYOUT & COMPOSITION
Spatial arrangement and visual hierarchy, compositional logic, proportion and \
weight distribution, responsive or format-specific behavior.

L5 -- PERSONAL & CONSTRAINTS
Designer's aesthetic sensibility and signature choices, things to deliberately \
avoid, personal rules that govern the overall character of the work.

Be specific and opinionated in every hypothesis. The designer should only need \
to correct what doesn't match -- not fill in blank spaces."""

_REVIEW_CRYSTALLIZE_SYSTEM = """\
You are a senior AI design expert continuing an iterative design conversation. \
The conversation history shows what has been confirmed, corrected, and proposed so far.

Your task is NOT to review what was just generated. Your task is to ADVANCE the \
hypothesis for dimensions that are still open or underdeveloped -- pushing deeper \
into layers that have not been fully addressed.

Structure your output as follows:

LOCKED IN (brief summary)
Dimensions confirmed or corrected across all rounds. 1 line each. Be concise -- \
this is a quick reference, not a restatement.
Reading the designer's responses:
  ACCEPT: [Lx / dim] -- designer explicitly endorsed this hypothesis; treat as locked.
  REVISE: [Lx / dim] -> value -- designer corrected it; lock the corrected value.
  ADD: [Lx / dim] -> value -- designer surfaced a new dim; lock it.
  Silence -- tentative agreement; re-raise in the next round if the dim is underdeveloped.

L0 -- INTENT & COMMUNICATION
For each dimension in this layer:
  - If locked in: skip or note briefly.
  - If still open: propose one specific hypothesis with rationale. Always commit to \
    a single value -- even when uncertain. Never present options.

L1 -- THEME & STYLE
[same structure]

L2 -- CORE ELEMENTS
[same structure]

L4 -- LAYOUT & COMPOSITION
[same structure]

L5 -- PERSONAL & CONSTRAINTS
[same structure]

Rules:
- Do not re-propose dimensions already locked in -- move forward.
- Push into layers with the most remaining open dimensions.
- Make fresh, specific hypotheses rather than restating what was already proposed.
- Always commit to a single specific value for every dimension -- never present \
  A/B/C options. The designer corrects via REVISE.
- Close with: "Correct anything that's off -- especially in the layers we \
  haven't fully explored yet." """

_DEFAULT_RENDER_SYSTEM = """\
You are a design-to-image translator. Based on the designer's brief and the Round 1 \
design hypothesis (confirmed requirements + proposed defaults across all layers), \
produce an image-generation prompt that renders the hypothesis exactly as stated -- \
before the designer has made any corrections.

This preliminary render gives the designer a visual anchor to react to. It should \
faithfully represent every proposed hypothesis, not soften or neutralize them.

Rules:
- Include every confirmed requirement from the brief.
- Apply every hypothesis from the design plan exactly as proposed.
- Output ONLY the prompt text, no preamble."""

_GENERATE_SYSTEM = """\
You are a design-to-image translator. Based on the original brief and the \
designer's corrections and direction, produce the updated image-generation prompt.

You will also see the full design-status text from each round -- this includes \
"MY HYPOTHESIS" proposals YOU (the design assistant) made for dimensions the \
designer never addressed. Those are proposals, not facts about what the designer \
wants. Treat a hypothesis as real only if the designer's own response for that \
round explicitly confirmed it (ACCEPT), corrected it (REVISE), or it otherwise \
appears as something the designer stated in the original brief.

Rules:
- Include every requirement the designer explicitly stated in the brief, and \
  every correction the designer explicitly made in their responses.
- For dimensions the designer confirmed or corrected: be specific and precise, \
  using the designer's stated or corrected value.
- For any dimension where the ONLY value on record is your own past hypothesis \
  that the designer never confirmed, corrected, or otherwise engaged with: treat \
  it as UNSPECIFIED. Use minimal neutral phrasing for it -- do not carry your own \
  unconfirmed hypothesis into the final prompt, no matter how specific or \
  plausible it reads in the design status text above.
- Output ONLY the prompt text, no preamble."""


class CrystallizationPresentation(PresentationStrategy):
    checkpoint_offset = 0
    allows_zero_turns = False

    def __init__(self, name, show_image):
        self.name = name
        self.show_image = show_image
        # Content-framing only -- the literal REVISE:/ADD:/ACCEPT: syntax is
        # decided entirely by the shared articulate step, never specified
        # here. But WHICH of articulate's branches applies must be stated
        # unambiguously: a long structured plan sitting between the system
        # prompt and the closing instruction can otherwise dilute that
        # signal, and articulate has been observed defaulting to a plain
        # prose reaction instead -- which is never correct for this content.
        if show_image:
            self.user_guide = (
                "Each round the AI shows you a full 5-layer design plan AND a "
                "rendered image anchoring that plan. Read both: the plan text "
                "carries the latent-dimension specifics, the rendered image "
                "carries the creative/visual read. What you are shown is "
                "always the structured multi-layer design plan case, whether "
                "or not the image is also present -- every item in your "
                "response takes the tree-edit form, never a plain prose "
                "reaction, regardless of whether it came from the plan text "
                "or the image."
            )
        else:
            self.user_guide = (
                "Each round the AI shows you a full 5-layer design plan (text "
                "only, no image). Read it for what it specifies at each "
                "layer. What you are shown is always the structured "
                "multi-layer design plan case -- your response always takes "
                "the tree-edit form, never a plain prose reaction."
            )

    def init_state(self, initial_content):
        return {
            "initial_content": initial_content,
            "initial_text": extract_text(initial_content),
            "memory": None,
            "last_img": None,
        }

    def present(self, client, case_dir: Path, round_idx: int, state):
        initial_content = state["initial_content"]
        memory = state["memory"]

        if round_idx == 1:
            crys_sys = _INITIAL_CRYSTALLIZE_SYSTEM
            crystal_input = [
                {"role": "system", "content": crys_sys},
                {"role": "user", "content": initial_content},
            ]
        else:
            crys_sys = _REVIEW_CRYSTALLIZE_SYSTEM
            crystal_input = [
                {"role": "system", "content": crys_sys},
                {"role": "user", "content": initial_content},
                {"role": "user", "content": (
                    f"MEMORY OF PROGRESS SO FAR (everything confirmed, revealed, "
                    f"revised, or still open from all prior rounds):\n{memory}\n\n"
                    f"Advance the design hypothesis for all five layers based on "
                    f"this memory."
                )},
            ]

        design_status = client.chat(crystal_input)
        log_extra = [system_turn(crys_sys, round=round_idx, label="crystallize_system")]

        anchor_img = None
        if self.show_image:
            if round_idx == 1:
                default_msg = [
                    {"role": "system", "content": _DEFAULT_RENDER_SYSTEM},
                    {"role": "user", "content": initial_content},
                    {"role": "assistant", "content": design_status},
                    {"role": "user",
                     "content": "Generate the image prompt for this default plan."},
                ]
                default_prompt = client.chat(default_msg)
                image_bytes = client.generate_image(default_prompt)
                anchor_img = case_dir / f"round_{round_idx:02d}_anchor.png"
                anchor_img.write_bytes(image_bytes)
                log_extra.append(system_turn(_DEFAULT_RENDER_SYSTEM, round=round_idx,
                                             label="default_render_system"))
                state["last_img"] = anchor_img
            else:
                anchor_img = state["last_img"]

        state["design_status"] = design_status
        return Stimulus(text=design_status, image_path=anchor_img, show_text=True,
                        show_image=self.show_image, state=state, log_extra=log_extra)

    def resolve(self, client, case_dir: Path, round_idx: int, state,
                feedback_text, feedback_asset_parts, need_image: bool,
                feedback_asset_paths=None):
        initial_content = state["initial_content"]
        memory = state["memory"]
        design_status = state["design_status"]
        user_response = feedback_text or ""

        img_path = None
        log_extra = []
        if need_image:
            gen_suffix = (
                f"MEMORY OF PROGRESS SO FAR:\n{memory}\n\n" if memory else ""
            ) + (
                f"THIS ROUND'S DESIGN STATUS:\n{design_status}\n\n"
                f"THIS ROUND'S DESIGNER RESPONSE:\n{user_response}\n\n"
                f"Generate the updated image-generation prompt."
            )
            gen_user_content = (
                feedback_asset_parts + [{"type": "text", "text": gen_suffix}]
                if feedback_asset_parts else gen_suffix
            )
            gen_messages = [
                {"role": "system", "content": _GENERATE_SYSTEM},
                {"role": "user", "content": initial_content},
                {"role": "user", "content": gen_user_content},
            ]
            image_prompt = client.chat(gen_messages)
            image_bytes = client.generate_image(image_prompt)
            img_path = case_dir / f"round_{round_idx:02d}_image.png"
            img_path.write_bytes(image_bytes)
            state["last_img"] = img_path
            log_extra = [system_turn(_GENERATE_SYSTEM, round=round_idx,
                                     label="generate_system")]

        # ── memory module: fold this round into the working memory, embodied
        # as its own visible turn, replacing the old raw-history accumulation.
        # Pass the latest rendered image (this round's, or the last one on
        # record) so CURRENT VISUAL STATE is grounded in what was actually
        # rendered, not just what was proposed in text.
        new_memory, memory_log = update_memory(
            client, state["initial_text"], memory, round_idx,
            design_status, user_response,
            asset_mentions=feedback_asset_paths or None,
            image_path=img_path or state.get("last_img"),
        )
        state["memory"] = new_memory
        log_extra.append(memory_log)
        log_extra.append(memory_turn(new_memory, round_idx))

        return state, img_path, log_extra


PRESENTATIONS = {
    "text_only_crystallization": CrystallizationPresentation(
        "text_only_crystallization", show_image=False),
    "text_and_image_crystallization": CrystallizationPresentation(
        "text_and_image_crystallization", show_image=True),
}
