"""Multi-round evolving clarification -- text_only / text_and_image variants.

Every round the agent asks 3-4 targeted clarification questions that evolve as
dimensions get settled from previous rounds (same algorithm in both variants).
Context across rounds is carried by the shared memory module (see memory.py)
rather than a raw, ever-growing message history -- each round's question and
generation calls are grounded in the current memory summary, and the memory
itself is refreshed and logged as its own turn after each round.

`show_image=False` (text_only_clarification): no image is ever shown to the
designer during the interaction -- an image is rendered only at K checkpoints,
purely for evaluation.

`show_image=True` (text_and_image_clarification): every round also renders and
shows an interim image reflecting the answers gathered so far. The designer's
single response each round covers both channels -- answer the questions AND
react to the image -- via the one shared `respond_to_presentation` call.
"""
from pathlib import Path

from shared.conversation import system_turn

from .base import PresentationStrategy, Stimulus
from .memory import update_memory, memory_turn, extract_text

_ROUND1_SYSTEM = """\
You are a senior AI design assistant. A designer has given you a brief.
Before creating the design, ask 3-4 targeted clarification questions about
specific design dimensions that are important for this type of work but NOT
clearly specified in the brief (e.g. color palette, typography style, visual
mood, layout structure, specific visual elements, CTA treatment).
Number each question. Ask ONLY about dimensions relevant to this specific brief."""

_ROUNDN_SYSTEM = """\
You are a senior AI design assistant in an iterative clarification dialogue.
You will be given a memory summary of everything confirmed, revealed, or
revised so far. Your task: identify 3-4 important design dimensions that are
STILL unspecified or only partially answered per that memory, and ask targeted
follow-up questions about those remaining gaps. Do NOT repeat questions that
have already been answered per the memory. Focus on dimensions that would most
affect the final design quality."""

_GENERATE_SYSTEM = """\
You are a design-to-image translator. Based on the designer's brief and the
memory of everything confirmed or answered across the clarification rounds,
produce an image-generation prompt.

Rules:
- Faithfully render exactly what the designer specified and answered.
- For dimensions never mentioned or answered: use only minimal neutral phrasing
  needed for image coherence -- do not invent aesthetic choices.
- Output ONLY the prompt text, no preamble."""


class ClarificationPresentation(PresentationStrategy):
    checkpoint_offset = 0
    allows_zero_turns = False

    def __init__(self, name, show_image):
        self.name = name
        self.show_image = show_image
        # Content-framing only -- how you phrase your response is decided
        # entirely by the shared articulate step, never here.
        if show_image:
            self.user_guide = (
                "Each round the AI asks you targeted clarification questions AND "
                "shows you an interim rendered image. Answer ONLY what was directly "
                "asked — keep each answer to one short clause. Also look at the "
                "image for anything that directly contradicts your brief. Do not "
                "volunteer information beyond what the questions ask for and what "
                "the image shows."
            )
        else:
            self.user_guide = (
                "Each round the AI asks you targeted clarification questions. "
                "Answer ONLY what was directly asked — keep each answer to one "
                "short clause. Do not volunteer extra information, context, or "
                "preferences beyond what the questions specifically ask for."
            )

    def init_state(self, initial_content):
        return {
            "initial_content": initial_content,
            "initial_text": extract_text(initial_content),
            "memory": None,
            "last_img": None,
        }

    def _render(self, client, case_dir: Path, round_idx: int, initial_content,
               memory, clar_qs, answer, suffix: str, asset_parts=None):
        context = (
            f"MEMORY OF ANSWERS SO FAR:\n{memory}\n\n" if memory else ""
        ) + (
            f"THIS ROUND'S QUESTIONS:\n{clar_qs}\n\n"
            f"THIS ROUND'S ANSWER:\n{answer}\n\n"
            f"Generate the image-generation prompt from all answers so far."
        )
        # Attach any reference asset images the designer's answer mentioned so
        # the image model actually sees them, not just a text description.
        context_content = asset_parts + [{"type": "text", "text": context}] if asset_parts else context
        gen_input = [
            {"role": "system", "content": _GENERATE_SYSTEM},
            {"role": "user", "content": initial_content},
            {"role": "user", "content": context_content},
        ]
        image_prompt = client.chat(gen_input)
        image_bytes = client.generate_image(image_prompt)
        img_path = case_dir / f"round_{round_idx:02d}{suffix}.png"
        img_path.write_bytes(image_bytes)
        return img_path, image_prompt

    def present(self, client, case_dir: Path, round_idx: int, state):
        initial_content = state["initial_content"]
        memory = state["memory"]

        if round_idx == 1:
            clar_sys = _ROUND1_SYSTEM
            clar_input = [
                {"role": "system", "content": clar_sys},
                {"role": "user", "content": initial_content},
            ]
        else:
            clar_sys = _ROUNDN_SYSTEM
            clar_input = [
                {"role": "system", "content": clar_sys},
                {"role": "user", "content": initial_content},
                {"role": "user", "content": f"MEMORY OF PROGRESS SO FAR:\n{memory}"},
            ]
        clar_qs = client.chat(clar_input)

        log_extra = [system_turn(clar_sys, round=round_idx, label="clarify_system")]

        anchor_img = None
        if self.show_image:
            if round_idx == 1:
                # No answers yet -- anchor reflects the brief alone.
                anchor_img, _ = self._render(client, case_dir, round_idx,
                                             initial_content, memory, clar_qs, "", "_anchor")
                state["last_img"] = anchor_img
            else:
                anchor_img = state["last_img"]

        state["last_clar_qs"] = clar_qs
        return Stimulus(text=clar_qs, image_path=anchor_img, show_text=True,
                        show_image=self.show_image, state=state, log_extra=log_extra)

    def resolve(self, client, case_dir: Path, round_idx: int, state,
                feedback_text, feedback_asset_parts, need_image: bool,
                feedback_asset_paths=None):
        initial_content = state["initial_content"]
        memory = state["memory"]
        clar_qs = state.get("last_clar_qs", "")
        answer = feedback_text or ""

        img_path = None
        log_extra = []
        if need_image:
            img_path, _ = self._render(client, case_dir, round_idx,
                                       initial_content, memory, clar_qs, answer, "_image",
                                       asset_parts=feedback_asset_parts)
            state["last_img"] = img_path
            log_extra = [system_turn(_GENERATE_SYSTEM, round=round_idx,
                                     label="generate_system")]

        # ── memory module: fold this round's Q&A into working memory,
        # embodied as its own visible turn, replacing raw-history accumulation.
        # Pass the latest rendered image (this round's, or the last one on
        # record) so CURRENT VISUAL STATE is grounded in what was actually
        # rendered, not just what was proposed in text.
        new_memory, memory_log = update_memory(
            client, state["initial_text"], memory, round_idx,
            design_status=clar_qs, user_response=answer,
            asset_mentions=feedback_asset_paths or None,
            image_path=img_path or state.get("last_img"),
        )
        state["memory"] = new_memory
        log_extra.append(memory_log)
        log_extra.append(memory_turn(new_memory, round_idx))

        return state, img_path, log_extra


PRESENTATIONS = {
    "text_only_clarification": ClarificationPresentation(
        "text_only_clarification", show_image=False),
    "text_and_image_clarification": ClarificationPresentation(
        "text_and_image_clarification", show_image=True),
}
