"""Multi-round iterative image generation -- caption / image / caption+image feedback.

One algorithm, three presentation configurations. Each round the agent expands the
conversation so far into an image-generation prompt and renders it; what differs
between `caption`, `image_only`, and `caption_and_image` is only which parts of that
round's output (the prompt text, the rendered image, or both) are shown to the
designer when asking for feedback.

Checkpoint offset = 1: a round's image is produced *before* that round's feedback is
collected, so the image at round r reflects only r-1 feedback turns.
"""
from pathlib import Path

from shared.conversation import system_turn

from .base import PresentationStrategy, Stimulus

_AGENT_SYSTEM = """\
You are a design-to-image translator working across revision rounds. Each round, output:
1) One sentence acknowledging what the designer just specified or corrected.
2) A line exactly: "Updated design prompt:"
   followed by an image-generation prompt that faithfully incorporates ALL \
requirements the designer has stated across all rounds so far.

Rules for the prompt:
- Include only what the designer has actually specified or corrected.
- For dimensions never mentioned by the designer: use minimal neutral phrasing \
  needed for image coherence -- do not invent aesthetic choices.
- Do not add creative embellishments beyond the designer's stated requirements."""


def _extract_image_prompt(text):
    marker = "Updated design prompt:"
    idx = text.find(marker)
    if idx != -1:
        return text[idx + len(marker):].strip()
    return text.strip()


class IterativeGenerationPresentation(PresentationStrategy):
    checkpoint_offset = 1
    allows_zero_turns = False

    def __init__(self, name, show_text, show_image):
        self.name = name
        self.show_text = show_text
        self.show_image = show_image
        # Content-framing only -- how you phrase your response is decided
        # entirely by the shared articulate step, never here.
        if show_text and show_image:
            self.user_guide = (
                "Each round the AI shows you its image-generation prompt (the caption) "
                "AND the rendered image. Identify the clearest contradictions between "
                "what you see/read and what your brief requires. Use the caption to "
                "catch specification mismatches and the image to catch visual ones. "
                "Only raise something if it directly contradicts a requirement you hold."
            )
        elif show_text:
            self.user_guide = (
                "Each round the AI shows you its image-generation prompt (the caption) "
                "— no rendered image. Your task is narrow: identify ONLY the clearest, "
                "most direct contradiction between what the caption specifies and your "
                "stated brief. A caption that does not mention a dimension is NOT a "
                "contradiction. If nothing directly contradicts your brief, write a "
                "brief acknowledgment."
            )
        else:
            self.user_guide = (
                "Each round the AI shows you only the rendered image — no caption or "
                "prompt text. Identify the clearest visual contradictions between what "
                "you see and your stated brief requirements. Raise only what directly "
                "contradicts a requirement you hold."
            )

    def init_state(self, initial_content):
        return {
            "messages": [
                {"role": "system", "content": _AGENT_SYSTEM},
                {"role": "user", "content": initial_content},
            ],
        }

    def present(self, client, case_dir: Path, round_idx: int, state):
        messages = state["messages"]
        agent_response = client.chat(messages)
        image_prompt = _extract_image_prompt(agent_response)

        image_bytes = client.generate_image(image_prompt)
        round_img = case_dir / f"round_{round_idx:02d}_image.png"
        round_img.write_bytes(image_bytes)

        messages.append({"role": "assistant", "content": agent_response})
        state["last_agent_response"] = agent_response
        state["last_image_prompt"] = image_prompt

        log_extra = [system_turn(_AGENT_SYSTEM, label="agent_system")] if round_idx == 1 else []
        return Stimulus(text=image_prompt, image_path=round_img,
                        show_text=self.show_text, show_image=self.show_image, state=state,
                        log_extra=log_extra)

    def resolve(self, client, case_dir: Path, round_idx: int, state,
                feedback_text, feedback_asset_parts, need_image: bool,
                feedback_asset_paths=None):
        if feedback_text is not None:
            # Attach any reference asset images the designer's feedback mentioned
            # (e.g. "use the packaging like [asset]") so the next round's
            # generation call actually sees them, not just their text description.
            content = (
                feedback_asset_parts + [{"type": "text", "text": feedback_text}]
                if feedback_asset_parts else feedback_text
            )
            state["messages"].append({"role": "user", "content": content})
        # The image produced in present() this round IS the checkpoint artifact.
        return state, case_dir / f"round_{round_idx:02d}_image.png", []


PRESENTATIONS = {
    "caption": IterativeGenerationPresentation("caption", show_text=True, show_image=False),
    "image_only": IterativeGenerationPresentation("image_only", show_text=False, show_image=True),
    "caption_and_image": IterativeGenerationPresentation(
        "caption_and_image", show_text=True, show_image=True),
}
