"""Shared presentation-strategy interface.

Every pipeline variant (no_interaction / caption / image_only / caption_and_image /
text_only_clarification / text_and_image_clarification / text_only_crystallization /
text_and_image_crystallization) is one `PresentationStrategy` instance. The engine
(`Agent_Baseline/engine.py`) drives every strategy through the same three phases
each round:

  A. present(...) -- strategy produces this round's stimulus (text and/or image,
     plus flags saying which parts are actually shown to the user this round).
  B. collect feedback -- engine-owned; the ONE shared call to
     `user_agent.respond_to_presentation(strategy.user_guide, text=..., image_path=...)`.
  C. resolve(...) -- strategy folds the feedback into its state and returns this
     round's checkpoint-worthy image.

`checkpoint_offset` says whether a round's checkpoint image already reflects that
same round's feedback (0 -- clarification/crystallization, where feedback happens
before the round's final render) or only the *previous* round's feedback (1 --
iterative_generation, where the round's image is produced before feedback is
collected).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Stimulus:
    """What a presentation strategy produced this round (phase A)."""
    text: str | None
    image_path: Path | None
    show_text: bool
    show_image: bool
    state: Any
    # Extra already-built conversation turns (e.g. the system prompt used this
    # round) the presentation wants logged alongside its stimulus. Built with
    # shared.conversation.make_turn / system_turn.
    log_extra: list = field(default_factory=list)


class PresentationStrategy:
    """Base class documenting the interface every presentation strategy implements."""

    name: str = "base"
    user_guide: str = ""
    checkpoint_offset: int = 0
    allows_zero_turns: bool = False

    def init_state(self, initial_content) -> Any:
        raise NotImplementedError

    def present(self, client, case_dir: Path, round_idx: int, state: Any) -> Stimulus:
        """Phase A. Produce this round's stimulus."""
        raise NotImplementedError

    def resolve(self, client, case_dir: Path, round_idx: int, state: Any,
                feedback_text: str | None, feedback_asset_parts: list,
                need_image: bool, feedback_asset_paths: list | None = None):
        """Phase C. Fold `feedback_text` (None on the last round) into `state` and
        return (new_state, checkpoint_image_path, log_extra). `checkpoint_image_path`
        may be None if `need_image` is False and this round isn't otherwise
        render-worthy. `log_extra` is a list of extra conversation turns (e.g. the
        generation system prompt) to log alongside the checkpoint image.
        `feedback_asset_parts` are reference-asset image content parts for any
        asset-tagged dimension the designer mentioned in `feedback_text` (may be
        empty) -- most strategies ignore this; crystallization forwards them into
        its generation call so the image model sees the referenced asset.
        `feedback_asset_paths` is the human-readable [{dimension, path}] form of
        the same set, for logging/memory purposes (e.g. a memory module noting
        which reference assets were mentioned this round) -- distinct from
        `feedback_asset_parts` since the latter only carries base64 image data."""
        raise NotImplementedError
