"""
Proactive Design Agent — revised interaction model.

The crystallization is shared directly with the designer, not kept internal.
The designer sees exactly what the agent has confirmed, what it's assuming by
default, and what it genuinely needs input on. Their response surfaces latent
preferences naturally as corrections to wrong defaults.

Flow:
  1. Designer sends brief (explicit intents only)
  2. Agent crystallizes: produces a TRANSPARENT design status
     — CONFIRMED FROM BRIEF | DEFAULT PLAN | OPEN QUESTIONS
  3. Designer responds to that status:
     — confirms correct defaults, corrects wrong ones, answers open questions
  4. Agent synthesizes everything → final image prompt → render
"""
import json
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.config import TEXT_MODEL, IMAGE_MODEL
from shared.conversation import make_turn, system_turn

_CRYSTALLIZE_SYSTEM = """\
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
List 8–12 dimensions. This is the most important section — the designer will correct \
you here on anything that doesn't match their actual preferences.
- [dimension]: [my planned choice] — [brief reason / what this achieves]

OPEN QUESTIONS — I need your specific input on these:
3–5 dimensions where you genuinely cannot make a good default without more information. \
Each must be a concrete, specific question with 2–3 directional options.
- [dimension]: [why you need input here] → [Question with Option A / Option B / Option C]"""


_GENERATE_SYSTEM = """\
You are a design-to-image translator. Based on everything established — the initial \
brief, the design plan, and the designer's corrections and answers — produce the \
image-generation prompt.

Rules:
- Include every confirmed requirement and every correction the designer gave.
- For dimensions the designer explicitly confirmed or corrected: be specific and precise.
- For dimensions that were raised as uncertain but left unanswered: use minimal \
  neutral phrasing — do not resolve them with your own aesthetic choices.
- Output ONLY the prompt text, no preamble."""


class ProactiveDesignAgent:
    def __init__(self, client, output_dir="outputs"):
        self.client = client
        self.output_dir = Path(output_dir)

    def run(self, user_agent, designer_data, case_idx):
        t0 = time.time()
        case_dir = self.output_dir / f"case_{case_idx:03d}"
        case_dir.mkdir(parents=True, exist_ok=True)

        conversation = []

        # ── Step 1: Receive designer's brief ────────────────────────────────
        initial_text, asset_parts = user_agent.get_initial_message_with_assets()
        if asset_parts:
            initial_content = [{"type": "text", "text": initial_text}] + asset_parts
        else:
            initial_content = initial_text
        conversation.append(make_turn("user", initial_content, step="initial_brief"))

        # ── Step 2: Crystallize — produce transparent design status ─────────
        # This is shared with the designer, not kept internal.
        conversation.append(system_turn(_CRYSTALLIZE_SYSTEM, step="crystallize_system"))
        crystal_messages = [
            {"role": "system", "content": _CRYSTALLIZE_SYSTEM},
            {"role": "user",   "content": initial_content},
        ]
        design_status = self.client.chat(crystal_messages)
        t1 = time.time()
        conversation.append(make_turn("assistant", design_status, step="design_status"))

        # ── Step 3: Designer responds to the design status ──────────────────
        # They see: confirmed specs, default plan, open questions.
        # They respond: confirm correct defaults, correct wrong ones, answer open questions.
        # Latent preferences surface naturally as corrections to wrong defaults.
        user_response = user_agent.respond_to_crystallization(design_status)
        t2 = time.time()
        conversation.append(make_turn("user", user_response, step="designer_response"))

        # ── Step 4: Generate final image prompt ──────────────────────────────
        conversation.append(system_turn(_GENERATE_SYSTEM, step="generate_system"))
        gen_messages = [
            {"role": "system",    "content": _GENERATE_SYSTEM},
            {"role": "user",      "content": initial_content},
            {"role": "assistant", "content": design_status},
            {"role": "user",      "content": user_response},
            {"role": "user",      "content": "Generate the final image-generation prompt."},
        ]
        final_prompt = self.client.chat(gen_messages)
        t3 = time.time()
        conversation.append(make_turn("assistant", final_prompt, step="final_prompt"))

        # ── Step 5: Render ───────────────────────────────────────────────────
        image_bytes = self.client.generate_image(final_prompt)
        t4 = time.time()

        png_path = case_dir / "final_image.png"
        png_path.write_bytes(image_bytes)
        conversation.append(make_turn(
            "image_output", final_prompt,
            image_path=str(png_path), step="final_image",
        ))

        (case_dir / "design_status.txt").write_text(design_status)

        meta = {
            "case_idx":    case_idx,
            "entry_idx":   designer_data["entry_idx"],
            "designer_id": designer_data["designer_id"],
            "archetype":   designer_data["archetype"],
            "designer_summary": user_agent.get_designer_summary(),
            "text_model":  getattr(self.client, "text_model", TEXT_MODEL),
            "image_model": getattr(self.client, "image_model", IMAGE_MODEL),
            "final_prompt": final_prompt,
            "timing": {
                "crystallize_s":   round(t1 - t0, 2),
                "user_response_s": round(t2 - t1, 2),
                "generate_s":      round(t3 - t2, 2),
                "render_s":        round(t4 - t3, 2),
                "total_s":         round(t4 - t0, 2),
            },
        }
        (case_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        (case_dir / "conversation.json").write_text(json.dumps(conversation, indent=2))
        return png_path, meta
