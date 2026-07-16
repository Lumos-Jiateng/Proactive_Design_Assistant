"""Single-round, no-LLM-expansion control condition.

The designer's brief is image-prompt-ready by design -- no expansion LLM call.
For cases with reference assets, a minimal asset-integration step incorporates
visual descriptions of those assets without changing the brief otherwise.

K is always 0: no feedback is ever collected, so this strategy never builds a
user-facing prompt at all.
"""
from pathlib import Path

from shared.conversation import system_turn

from .base import PresentationStrategy, Stimulus

_ASSET_INTEGRATE_SYSTEM = """\
You are given a designer's image-generation prompt and one or more reference asset \
images. For each reference asset, insert a precise visual description of what it \
looks like into the prompt at the most appropriate place. Do not change, reorder, or \
add anything else. Output only the updated prompt text, no preamble."""


class NoInteractionPresentation(PresentationStrategy):
    name = "no_interaction"
    user_guide = ""
    checkpoint_offset = 0
    allows_zero_turns = True

    def init_state(self, initial_content):
        return {"initial_content": initial_content}

    def present(self, client, case_dir: Path, round_idx: int, state):
        initial_content = state["initial_content"]
        if isinstance(initial_content, list):
            text_part = next(p["text"] for p in initial_content if p.get("type") == "text")
            asset_parts = [p for p in initial_content if p.get("type") != "text"]
        else:
            text_part, asset_parts = initial_content, []

        log_extra = []
        if asset_parts:
            messages = [
                {"role": "system", "content": _ASSET_INTEGRATE_SYSTEM},
                {"role": "user", "content": [{"type": "text", "text": text_part}] + asset_parts},
            ]
            image_prompt = client.chat(messages)
            log_extra.append(system_turn(_ASSET_INTEGRATE_SYSTEM, round=round_idx,
                                         label="asset_integrate_system"))
        else:
            image_prompt = text_part

        image_bytes = client.generate_image(image_prompt)
        round_img = case_dir / f"round_{round_idx:02d}_image.png"
        round_img.write_bytes(image_bytes)

        state["image_prompt"] = image_prompt
        return Stimulus(text=image_prompt, image_path=round_img,
                        show_text=False, show_image=False, state=state,
                        log_extra=log_extra)

    def resolve(self, client, case_dir: Path, round_idx: int, state,
                feedback_text, feedback_asset_parts, need_image: bool,
                feedback_asset_paths=None):
        # No feedback loop -- the image produced in present() is the final artifact.
        return state, case_dir / f"round_{round_idx:02d}_image.png", []
