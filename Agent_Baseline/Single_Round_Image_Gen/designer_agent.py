"""Single-round image generation.

The designer's brief is now image-prompt-ready by design — no expansion LLM call.
For cases with reference assets, a minimal asset-integration step incorporates
visual descriptions of those assets without changing the brief otherwise.
"""
import json
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.config import TEXT_MODEL, IMAGE_MODEL
from shared.conversation import make_turn, system_turn

_ASSET_INTEGRATE_SYSTEM = """\
You are given a designer's image-generation prompt and one or more reference asset \
images. For each reference asset, insert a precise visual description of what it \
looks like into the prompt at the most appropriate place. Do not change, reorder, or \
add anything else. Output only the updated prompt text, no preamble."""


class SingleRoundDesignerAgent:
    def __init__(self, client, output_dir="outputs"):
        self.client = client
        self.output_dir = Path(output_dir)

    def run(self, user_agent, designer_data, case_idx):
        t0 = time.time()
        case_dir = self.output_dir / f"case_{case_idx:03d}"
        case_dir.mkdir(parents=True, exist_ok=True)

        initial_text, asset_parts = user_agent.get_initial_message_with_assets()
        conversation = [make_turn("user", initial_text, label="initial_brief")]

        if asset_parts:
            # Minimal step: weave asset visuals into the prompt text
            user_content = [{"type": "text", "text": initial_text}] + asset_parts
            messages = [
                {"role": "system", "content": _ASSET_INTEGRATE_SYSTEM},
                {"role": "user",   "content": user_content},
            ]
            image_prompt = self.client.chat(messages)
            t1 = time.time()
            conversation.append(system_turn(_ASSET_INTEGRATE_SYSTEM, label="asset_integrate_system"))
            conversation.append(make_turn("assistant", image_prompt, label="image_prompt"))
        else:
            # Brief is already image-prompt-ready — use it directly
            image_prompt = initial_text
            t1 = time.time()
            conversation.append(make_turn("assistant", image_prompt, label="image_prompt"))

        image_bytes = self.client.generate_image(image_prompt)
        t2 = time.time()

        png_path = case_dir / "final_image.png"
        png_path.write_bytes(image_bytes)
        conversation.append(make_turn(
            "image_output", image_prompt,
            image_path=str(png_path), label="final_image",
        ))

        meta = {
            "case_idx":       case_idx,
            "entry_idx":      designer_data["entry_idx"],
            "designer_id":    designer_data["designer_id"],
            "archetype":      designer_data["archetype"],
            "designer_summary": user_agent.get_designer_summary(),
            "text_model":     getattr(self.client, "text_model", TEXT_MODEL),
            "image_model":    getattr(self.client, "image_model", IMAGE_MODEL),
            "image_prompt":   image_prompt,
            "timing": {
                "asset_integrate_s": round(t1 - t0, 2),
                "render_s":          round(t2 - t1, 2),
                "total_s":           round(t2 - t0, 2),
            },
        }
        (case_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        (case_dir / "conversation.json").write_text(json.dumps(conversation, indent=2))
        return png_path, meta
