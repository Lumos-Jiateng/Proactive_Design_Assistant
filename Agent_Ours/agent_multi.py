"""
Multi-Turn Proactive Design Agent.

Each round the agent crystallizes the CURRENT DESIGN STATE — what was built,
why those choices were made, what's still uncertain — and shares that status
with the designer. The designer responds by confirming what works, correcting
what doesn't, and redirecting the uncertain areas. This surfaces latent intents
as corrections to visible wrong assumptions, not as answers to generic questions.

Round 1: crystallize from the brief (same as single-shot Ours)
Round 2+: crystallize from the conversation history — the agent reflects on the
          design prompt it just generated, is transparent about its reasoning,
          and identifies what it knows is still weak or underdeveloped.
"""
import json
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.config import TEXT_MODEL, IMAGE_MODEL
from shared.conversation import make_turn, system_turn

# ── Round 1: interpret the brief ──────────────────────────────────────────────

_INITIAL_CRYSTALLIZE_SYSTEM = """\
You are a senior AI design expert. A designer has sent you a brief. Before generating \
anything, think through the complete design and produce a transparent design status \
that will be shared directly with the designer so they can align with you before \
generation begins.

Structure your output in exactly three sections:

CONFIRMED FROM YOUR BRIEF:
Everything you know for certain from what the designer stated. Be specific.
- [dimension]: [exactly what was stated or clearly implied]
(list every confirmed spec — do not invent or extend here)

MY CURRENT DESIGN PLAN (these are my defaults — please correct any that don't match your vision):
For every important design dimension NOT specified in the brief, state what you plan \
to do by default and why. Be transparent and honest about your assumptions. \
List 8–12 dimensions. This is where the designer should correct you on anything \
that doesn't match their actual vision.
- [dimension]: [my planned choice] — [brief reason / what this achieves]

OPEN QUESTIONS — I need your specific input on these:
3–5 dimensions where you genuinely cannot make a good default without more information. \
Each must be a concrete, specific question with 2–3 directional options.
- [dimension]: [why you need input] → [Question: Option A / Option B / Option C]"""


# ── Round 2+: reflect on the current design ───────────────────────────────────

_REVIEW_CRYSTALLIZE_SYSTEM = """\
You are a senior AI design expert. You have just produced a design prompt (shown below). \
Review ONLY what is in that specific prompt — not history, not prior rounds. \
Produce a transparent design status for the designer that reflects this current version.

Structure your output in exactly four sections:

WHAT'S IN THIS VERSION:
Every key design decision present in the current prompt. Be specific — cite exactly \
what was specified, not what you intended.
- [dimension]: [what the current prompt specifies]
(cover 6–10 dimensions)

MY DESIGN REASONING:
The logic behind 4–6 of the most consequential choices in this prompt. Be honest — \
flag where you made a guess or applied a default rather than knowing the answer.
- [dimension]: [why this choice was made / what assumption was applied]

STILL UNCERTAIN IN THIS VERSION:
Dimensions where the current prompt is weak, vague, or where you defaulted without \
confidence. These are where the designer's corrections add the most value right now.
- [dimension]: [what is uncertain or underdeveloped and why]
(4–6 items)

PROPOSED NEXT ITERATION FOCUS:
What you plan to refine or develop in the next version based on what is still uncertain.
- [dimension]: [proposed change or direction]
(3–5 items)

Close with: "Does this current version match your vision? Confirm what is working, \
correct what isn't, and give direction on the uncertain areas above." """


# ── Generation ────────────────────────────────────────────────────────────────

_GENERATE_SYSTEM = """\
You are a design-to-image translator. Based on the original brief, all rounds of \
design status, and all designer corrections and direction, produce the updated \
image-generation prompt.

Rules:
- Include every requirement and correction the designer has stated across all rounds.
- For dimensions the designer confirmed or corrected: be specific and precise.
- For dimensions raised but left unresolved by the designer: use minimal neutral \
  phrasing — do not fill gaps with your own aesthetic choices.
- Output ONLY the prompt text, no preamble."""


class AgentOursMulti:
    def __init__(self, client, max_rounds=3, output_dir="outputs"):
        self.client     = client
        self.max_rounds = max_rounds
        self.output_dir = Path(output_dir)

    def run(self, user_agent, designer_data, case_idx):
        t0 = time.time()
        case_dir = self.output_dir / f"case_{case_idx:03d}"
        case_dir.mkdir(parents=True, exist_ok=True)

        conversation = []
        timings      = []

        # ── Initial brief ────────────────────────────────────────────────────
        initial_text, asset_parts = user_agent.get_initial_message_with_assets()
        initial_content = (
            [{"type": "text", "text": initial_text}] + asset_parts
            if asset_parts else initial_text
        )
        conversation.append(make_turn("user", initial_content, step="initial_brief"))

        # history: prior rounds' design_status + designer_response + image_prompt
        # used ONLY in the generation step, not in crystallization
        history = []
        last_img = None
        last_image_prompt = None  # the most recently generated design prompt

        for r in range(1, self.max_rounds + 1):
            tr0 = time.time()

            # ── A: Crystallize current design state ──────────────────────────
            # Round 1: interpret the brief (no image yet)
            # Round 2+: review ONLY the most recent design prompt — not history
            if r == 1:
                crys_sys = _INITIAL_CRYSTALLIZE_SYSTEM
                crystal_input = [
                    {"role": "system", "content": crys_sys},
                    {"role": "user",   "content": initial_content},
                ]
            else:
                crys_sys = _REVIEW_CRYSTALLIZE_SYSTEM
                crystal_input = [
                    {"role": "system", "content": crys_sys},
                    {"role": "user",   "content": initial_content},
                    {"role": "assistant", "content": last_image_prompt},
                    {"role": "user",
                     "content": "Review the design prompt above and produce your design status report."},
                ]

            conversation.append(system_turn(crys_sys, step="crystallize_system", round=r))
            design_status = self.client.chat(crystal_input)
            conversation.append(make_turn("assistant", design_status,
                                          step="design_status", round=r))

            # ── B: Designer responds to design status ────────────────────────
            user_response = user_agent.respond_to_crystallization(design_status)
            conversation.append(make_turn("user", user_response,
                                          step="designer_response", round=r))

            # ── C: Generate image prompt ─────────────────────────────────────
            gen_messages = (
                [{"role": "system", "content": _GENERATE_SYSTEM},
                 {"role": "user",   "content": initial_content}]
                + history
                + [{"role": "assistant", "content": design_status},
                   {"role": "user",
                    "content": user_response
                    + "\n\nGenerate the updated image-generation prompt."}]
            )
            image_prompt = self.client.chat(gen_messages)
            last_image_prompt = image_prompt
            tr1 = time.time()
            conversation.append(make_turn("assistant", image_prompt,
                                          step="image_prompt", round=r))

            # ── D: Render ────────────────────────────────────────────────────
            image_bytes = self.client.generate_image(image_prompt)
            tr2 = time.time()

            round_img = case_dir / f"round_{r:02d}_image.png"
            round_img.write_bytes(image_bytes)
            last_img = round_img
            conversation.append(make_turn(
                "image_output", image_prompt,
                image_path=str(round_img), round=r,
            ))

            timings.append({
                "round":      r,
                "generate_s": round(tr1 - tr0, 2),
                "render_s":   round(tr2 - tr1, 2),
            })

            # Append to history for next round
            history += [
                {"role": "assistant",
                 "content": f"[Round {r} design status]\n{design_status}"},
                {"role": "user",
                 "content": f"[Round {r} designer response]\n{user_response}"},
                {"role": "assistant",
                 "content": f"[Round {r} design prompt generated]\n{image_prompt}"},
            ]

        # Final image = last round
        final_img = case_dir / "final_image.png"
        final_img.write_bytes(last_img.read_bytes())

        meta = {
            "case_idx":    case_idx,
            "entry_idx":   designer_data["entry_idx"],
            "designer_id": designer_data["designer_id"],
            "archetype":   designer_data["archetype"],
            "designer_summary": user_agent.get_designer_summary(),
            "text_model":  getattr(self.client, "text_model", TEXT_MODEL),
            "image_model": getattr(self.client, "image_model", IMAGE_MODEL),
            "max_rounds":  self.max_rounds,
            "timings":     timings,
            "total_s":     round(time.time() - t0, 2),
        }
        (case_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        (case_dir / "conversation.json").write_text(json.dumps(conversation, indent=2))
        return final_img, meta
