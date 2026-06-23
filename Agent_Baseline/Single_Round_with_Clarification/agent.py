"""Single-round generation preceded by one clarification round."""
import json
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.config import TEXT_MODEL, IMAGE_MODEL
from shared.conversation import make_turn, system_turn

_CLARIFY_SYSTEM = """\
You are a senior AI design assistant. A designer has given you a brief. \
Before creating the design, ask 3–5 targeted clarification questions about \
specific design dimensions that are important for this type of work but \
NOT clearly specified in the brief (e.g. exact color palette, typography \
style, mood/atmosphere, layout structure, specific visual elements). \
Number each question. Ask ONLY about dimensions relevant to this specific brief."""

_GENERATE_SYSTEM = """\
You are a design-to-image translator. Based on the designer's brief and their \
answers to your clarification questions, produce an image-generation prompt.

Rules:
- Faithfully render exactly what the designer specified and answered, in visual \
  terms the image model can act on.
- For dimensions that were neither briefed nor answered: use only minimal neutral \
  phrasing needed for image coherence — do not invent aesthetic choices.
- Do not add creative decisions beyond what the designer provided.
- Output ONLY the prompt text, no preamble."""


class ClarificationAgent:
    def __init__(self, client, output_dir="outputs"):
        self.client = client
        self.output_dir = Path(output_dir)

    def run(self, user_agent, designer_data, case_idx):
        t0 = time.time()
        case_dir = self.output_dir / f"case_{case_idx:03d}"
        case_dir.mkdir(parents=True, exist_ok=True)

        initial_text, asset_parts = user_agent.get_initial_message_with_assets()
        if asset_parts:
            initial_content = [{"type": "text", "text": initial_text}] + asset_parts
        else:
            initial_content = initial_text

        conversation = [
            system_turn(_CLARIFY_SYSTEM, label="clarify_system"),
            make_turn("user", initial_content, label="initial_brief"),
        ]

        clar_messages = [
            {"role": "system", "content": _CLARIFY_SYSTEM},
            {"role": "user",   "content": initial_content},
        ]
        clarification_qs = self.client.chat(clar_messages)
        t1 = time.time()
        conversation.append(make_turn("assistant", clarification_qs, label="clarification_questions"))

        user_clar_response = user_agent.respond(clarification_qs)
        t2 = time.time()
        conversation.append(make_turn("user", user_clar_response, label="clarification_answers"))

        conversation.append(system_turn(_GENERATE_SYSTEM, label="generate_system"))

        gen_messages = [
            {"role": "system",    "content": _GENERATE_SYSTEM},
            {"role": "user",      "content": initial_content},
            {"role": "assistant", "content": clarification_qs},
            {"role": "user",      "content": user_clar_response},
        ]
        expanded_prompt = self.client.chat(gen_messages)
        t3 = time.time()
        conversation.append(make_turn("assistant", expanded_prompt, label="generation_prompt"))

        image_bytes = self.client.generate_image(expanded_prompt)
        t4 = time.time()

        png_path = case_dir / "final_image.png"
        png_path.write_bytes(image_bytes)
        conversation.append(make_turn(
            "image_output", expanded_prompt,
            image_path=str(png_path), label="final_image",
        ))

        meta = {
            "case_idx":    case_idx,
            "entry_idx":   designer_data["entry_idx"],
            "designer_id": designer_data["designer_id"],
            "archetype":   designer_data["archetype"],
            "designer_summary": user_agent.get_designer_summary(),
            "text_model":  getattr(self.client, "text_model", TEXT_MODEL),
            "image_model": getattr(self.client, "image_model", IMAGE_MODEL),
            "expanded_prompt": expanded_prompt,
            "timing": {
                "clarify_s":      round(t1 - t0, 2),
                "user_respond_s": round(t2 - t1, 2),
                "generate_s":     round(t3 - t2, 2),
                "render_s":       round(t4 - t3, 2),
                "total_s":        round(t4 - t0, 2),
            },
        }
        (case_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        (case_dir / "conversation.json").write_text(json.dumps(conversation, indent=2))
        return png_path, meta
