"""The one shared orchestrator every pipeline variant runs through.

Every condition -- no_interaction, caption, image_only, caption_and_image,
text_only_clarification, text_and_image_clarification, text_only_crystallization,
text_and_image_crystallization -- is `DesignerAgent(client, presentation,
output_dir, k_checkpoints)` for a different `presentation` (see
`Agent_Baseline/presentations/`). The only things that vary across pipelines are:

  1. `k_checkpoints`   -- how many feedback turns are collected (0 for
                          no_interaction; {1, 3, 5} for everything else).
  2. `presentation`     -- the plugged-in strategy that decides what the
                          co-designer agent generates and shows each round
                          (`Agent_Baseline/presentations/*.py`).
  3. `presentation.user_guide` -- travels bundled with the strategy; it's the
                          only pipeline-specific text ever injected into the
                          designer's response prompt (see
                          `DesignerUserAgent.respond_to_presentation`).

This file owns: fetching the initial brief, running the round loop, collecting
feedback via the one shared `respond_to_presentation` call, checkpointing,
conversation/meta logging, and writing the final image. It never builds a
user-facing prompt itself -- that's the presentation's `user_guide` plus
whatever `text`/`image_path` the presentation produced this round.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from shared.config import TEXT_MODEL, IMAGE_MODEL
from shared.conversation import make_turn


class DesignerAgent:
    def __init__(self, client, presentation, output_dir="outputs", k_checkpoints=None):
        self.client = client
        self.presentation = presentation
        self.output_dir = Path(output_dir)
        self.k_checkpoints = set(k_checkpoints) if k_checkpoints else set()

        if presentation.allows_zero_turns:
            if self.k_checkpoints:
                raise ValueError(f"{presentation.name} never collects feedback; "
                                 f"k_checkpoints must be empty (got {self.k_checkpoints})")
        elif not self.k_checkpoints:
            raise ValueError(f"{presentation.name} requires at least one feedback "
                             f"turn -- k_checkpoints must be non-empty")

    def _max_rounds(self):
        if not self.k_checkpoints:
            return 1
        return max(self.k_checkpoints) + self.presentation.checkpoint_offset

    def _checkpoint_label(self, round_idx):
        """Return (k_label, is_checkpoint) for this round."""
        k_label = round_idx - self.presentation.checkpoint_offset
        is_checkpoint = k_label > 0 and k_label in self.k_checkpoints
        return k_label, is_checkpoint

    def _save_checkpoint(self, user_agent, case_dir, k, source_img):
        ck_dir = case_dir / f"checkpoint_K{k}"
        ck_dir.mkdir(exist_ok=True)
        shutil.copy2(source_img, ck_dir / "final_image.png")
        (ck_dir / "released_dims.json").write_text(
            json.dumps(user_agent.get_released_dims(), indent=2))
        (ck_dir / "token_burden.json").write_text(
            json.dumps(user_agent.get_token_burden(), indent=2))
        (ck_dir / "intent_selections.json").write_text(
            json.dumps(user_agent.get_intent_selections(), indent=2))
        revisions = user_agent.get_revisions()
        (ck_dir / "revisions.json").write_text(json.dumps(revisions, indent=2))
        if revisions:
            (ck_dir / "revised_intents.json").write_text(
                json.dumps(user_agent.get_all_intents(), indent=2))

    def run(self, user_agent, designer_data, case_idx):
        t0 = time.time()
        case_dir = self.output_dir / f"case_{case_idx:03d}"
        case_dir.mkdir(parents=True, exist_ok=True)

        initial_text, asset_parts, asset_paths = user_agent.get_initial_message_with_assets()
        initial_content = (
            [{"type": "text", "text": initial_text}] + asset_parts
            if asset_parts else initial_text
        )
        conversation = [make_turn(
            "user", initial_content, label="initial_brief",
            asset_paths=asset_paths or None,
        )]
        timings = []

        state = self.presentation.init_state(initial_content)
        max_rounds = self._max_rounds()
        final_image_path = None

        for r in range(1, max_rounds + 1):
            tr0 = time.time()

            stimulus = self.presentation.present(self.client, case_dir, r, state)
            conversation.extend(stimulus.log_extra)
            if stimulus.text is not None:
                conversation.append(make_turn(
                    "assistant", stimulus.text, round=r,
                    label="presentation_text", shown=stimulus.show_text,
                ))
            if stimulus.image_path is not None:
                conversation.append(make_turn(
                    "image_output", stimulus.text or "", image_path=str(stimulus.image_path),
                    round=r, label="presentation_image", shown=stimulus.show_image,
                ))
            state = stimulus.state

            is_last_round = (r == max_rounds)
            k_label, is_checkpoint = self._checkpoint_label(r)
            need_image = is_checkpoint or is_last_round or stimulus.show_image

            # Whether to skip feedback this round:
            #   allows_zero_turns (no_interaction): this presentation never
            #     collects feedback at all -- there is no reflect/articulate
            #     step, by definition of the condition (K is always 0). This
            #     must be checked independently of round/checkpoint logic,
            #     otherwise the single round still falls through to the
            #     "last round" branch below and wrongly triggers a real
            #     reflect/articulate exchange with nothing shown to react to
            #     (a real bug this fixes).
            #   Otherwise, on the truly last round, it depends on
            #   checkpoint_offset:
            #     offset=1 (iterative_generation): the round's image is
            #       produced in present() BEFORE feedback -- the last round's
            #       image is already final, and no later round exists to use
            #       feedback collected now, so skipping it there is correct.
            #     offset=0 (clarification/crystallization): resolve() uses
            #       THIS round's feedback to produce THIS round's own
            #       checkpoint image -- skipping feedback on the last round
            #       would silently produce checkpoint K's image with one
            #       fewer feedback turn baked in than K claims.
            skip_feedback = (
                self.presentation.allows_zero_turns
                or (is_last_round and self.presentation.checkpoint_offset == 1)
            )

            feedback_text = None
            feedback_asset_parts = []
            feedback_asset_paths = []
            if not skip_feedback:
                text_arg = stimulus.text if stimulus.show_text else None
                image_arg = (str(stimulus.image_path)
                            if (stimulus.show_image and stimulus.image_path) else None)
                feedback_text = user_agent.respond_to_presentation(
                    self.presentation.user_guide, text=text_arg, image_path=image_arg,
                )
                feedback_asset_parts = user_agent.get_last_response_asset_parts()
                feedback_asset_paths = user_agent.get_last_response_asset_paths()
                conversation.append(make_turn(
                    "user", feedback_text, round=r + 1, label="feedback",
                    asset_paths=feedback_asset_paths or None,
                ))

            state, ckpt_img, resolve_log = self.presentation.resolve(
                self.client, case_dir, r, state, feedback_text, feedback_asset_parts,
                need_image, feedback_asset_paths=feedback_asset_paths,
            )
            conversation.extend(resolve_log)
            if ckpt_img is not None and ckpt_img != stimulus.image_path:
                conversation.append(make_turn(
                    "image_output", "", image_path=str(ckpt_img),
                    round=r, label="round_image",
                ))

            timings.append({"round": r, "elapsed_s": round(time.time() - tr0, 2)})

            if is_checkpoint:
                self._save_checkpoint(user_agent, case_dir, k_label, ckpt_img or stimulus.image_path)
            if ckpt_img is not None:
                final_image_path = ckpt_img
            elif stimulus.image_path is not None:
                final_image_path = stimulus.image_path

        final_img = case_dir / "final_image.png"
        final_img.write_bytes(Path(final_image_path).read_bytes())

        meta = {
            "case_idx": case_idx,
            "entry_idx": designer_data["entry_idx"],
            "designer_id": designer_data["designer_id"],
            "archetype": designer_data["archetype"],
            "designer_summary": user_agent.get_designer_summary(),
            "presentation": self.presentation.name,
            "text_model": getattr(self.client, "text_model", TEXT_MODEL),
            "image_model": getattr(self.client, "image_model", IMAGE_MODEL),
            "max_rounds": max_rounds,
            "k_checkpoints": sorted(self.k_checkpoints),
            "timings": timings,
            "total_s": round(time.time() - t0, 2),
        }
        (case_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        (case_dir / "conversation.json").write_text(json.dumps(conversation, indent=2))
        return final_img, meta
