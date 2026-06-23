"""Multi-round iterative image generation with user revision requests."""
import json
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.config import TEXT_MODEL, IMAGE_MODEL
from shared.assets import make_image_content_part
from shared.conversation import make_turn, system_turn

_AGENT_SYSTEM = """\
You are a design-to-image translator working across revision rounds. Each round, output:
1) One sentence acknowledging what the designer just specified or corrected.
2) A line exactly: "Updated design prompt:"
   followed by an image-generation prompt that faithfully incorporates ALL \
   requirements the designer has stated across all rounds so far.

Rules for the prompt:
- Include only what the designer has actually specified or corrected.
- For dimensions never mentioned by the designer: use minimal neutral phrasing \
  needed for image coherence — do not invent aesthetic choices.
- Do not add creative embellishments beyond the designer's stated requirements."""


def _extract_image_prompt(text):
    marker = "Updated design prompt:"
    idx = text.find(marker)
    if idx != -1:
        return text[idx + len(marker):].strip()
    return text.strip()


class MultiRoundDesignerAgent:
    def __init__(self, client, max_rounds=5, output_dir="outputs"):
        self.client = client
        self.max_rounds = max_rounds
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

        messages = [
            {"role": "system", "content": _AGENT_SYSTEM},
            {"role": "user",   "content": initial_content},
        ]
        conversation = [
            system_turn(_AGENT_SYSTEM, label="agent_system"),
            make_turn("user", initial_content, label="initial_brief"),
        ]

        timings = []
        actual_rounds = 0

        for r in range(1, self.max_rounds + 1):
            actual_rounds = r
            tr0 = time.time()

            agent_response = self.client.chat(messages)
            image_prompt = _extract_image_prompt(agent_response)
            tr1 = time.time()

            image_bytes = self.client.generate_image(image_prompt)
            tr2 = time.time()

            round_img = case_dir / f"round_{r:02d}_image.png"
            round_img.write_bytes(image_bytes)

            messages.append({"role": "assistant", "content": agent_response})
            conversation.append(make_turn(
                "assistant", agent_response,
                image_prompt=image_prompt, round=r, label="generation",
            ))
            conversation.append(make_turn(
                "image_output", image_prompt,
                image_path=str(round_img), round=r, label="round_image",
            ))

            timings.append({
                "round": r,
                "expand_s": round(tr1 - tr0, 2),
                "render_s": round(tr2 - tr1, 2),
            })

            if r == self.max_rounds:
                break

            # Designer reacts naturally to the generated design — not programmatic sampling
            revision_text = user_agent.respond_to_image(image_prompt)

            messages.append({"role": "user", "content": revision_text})
            conversation.append(make_turn(
                "user", revision_text,
                round=r + 1, label="revision_request",
            ))

        last_img = case_dir / f"round_{actual_rounds:02d}_image.png"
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
            "actual_rounds": actual_rounds,
            "timings":     timings,
            "total_s":     round(time.time() - t0, 2),
        }
        (case_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        (case_dir / "conversation.json").write_text(json.dumps(conversation, indent=2))
        return final_img, meta
