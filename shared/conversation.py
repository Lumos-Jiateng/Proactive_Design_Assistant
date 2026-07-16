"""
Helpers for building and serializing conversation logs.

Every model input/output turn is recorded. Image content parts are stored
as {"type": "image_ref", "path": "..."} rather than base64 binary so logs
remain human-readable and disk-efficient.
"""
from pathlib import Path


def serialize_content(content, image_save_path=None):
    """
    Convert message content to a JSON-safe form.
    - str → returned as-is
    - list of parts → text parts kept; image_url parts stored as image_ref with path
      (path is image_save_path if provided, else the data-url truncated for reference)
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)

    result = []
    for part in content:
        if not isinstance(part, dict):
            result.append(str(part))
            continue
        if part.get("type") == "text":
            result.append({"type": "text", "text": part["text"]})
        elif part.get("type") == "image_url":
            url = (part.get("image_url") or {}).get("url", "")
            path_str = str(image_save_path) if image_save_path else (url[:60] + "…")
            result.append({"type": "image_ref", "path": path_str})
        else:
            result.append(part)
    return result


def make_turn(role, content, image_save_path=None, **meta):
    """Build one conversation turn dict."""
    turn = {"role": role, "content": serialize_content(content, image_save_path)}
    turn.update(meta)
    return turn


def system_turn(prompt_text, **meta):
    turn = {"role": "system", "content": prompt_text}
    turn.update(meta)
    return turn


def _emit_stage(result: list, stage: dict, meta: dict, stage_suffix: str = ""):
    """Append user_prompt_system + user_prompt_input + the stage's own raw
    response for a single LLM call (either a legacy single-stage call_log
    entry, or one entry of a multi-stage entry's `stages` list).

    The raw response matters most for a "reflect" stage: it's where the
    private MIND CHANGES + INTENT SELECTION decision actually lives, and
    nothing else in the conversation log otherwise surfaces it -- the
    designer-visible "user_response" turn only ever carries the LAST stage's
    (articulate's) output. Without this, each round's reveal/revise
    mind-space would be silently lost from the record.
    """
    sys_note = " [from cache — shows original prompt]" if stage.get("cached") else ""
    result.append({
        "role":    f"user_prompt_system{stage_suffix}",
        "content": stage["system_prompt"] + sys_note,
        **meta,
    })
    input_entry: dict = {
        "role":    f"user_prompt_input{stage_suffix}",
        "content": stage["user_input"],
        **meta,
    }
    if stage.get("has_image"):
        input_entry["has_image"] = True
        input_entry["image_path"] = stage.get("image_path")
    result.append(input_entry)
    if "response" in stage:
        result.append({
            "role":    f"user_stage_response{stage_suffix}",
            "content": stage["response"],
            **meta,
        })


def inject_user_detail(conversation: list, call_log: list) -> list:
    """
    Expand a conversation list into a fully transparent audit log.

    For every user turn, inserts the user-side LLM system prompt and formatted
    input that produced it, so the full generation context is visible.
    Simultaneously renames roles for clarity:
      user      → user_prompt_system[__stage] + user_prompt_input[__stage] + user_response
      system    → agent_prompt_system
      assistant → agent_response
      image_output, image_ref → unchanged

    A call_log entry may cover a single LLM call (e.g. get_briefing) or several
    sequential ones (e.g. respond_to_presentation's private "reflect" pass
    followed by its "articulate" pass, via an entry's `stages` list) -- either
    way it still corresponds to exactly ONE "user"-role turn in `conversation`,
    so the two lists stay in lockstep regardless of how many LLM calls a given
    designer-agent method makes internally.

    Parameters
    ----------
    conversation : list of turn dicts (as saved by pipeline agents)
    call_log     : list from user_agent.get_call_log()

    Returns
    -------
    list of enriched turn dicts
    """
    result = []
    call_idx = 0

    for turn in conversation:
        role = turn.get("role", "")
        meta = {k: v for k, v in turn.items() if k not in ("role", "content")}

        if role == "user":
            label = turn.get("label", "")
            if label in ("clarification_trigger", "generation_trigger"):
                # Pipeline-internal trigger injected by the agent — not a user-agent output.
                # Pass through with a distinct role; do NOT consume a call_log entry.
                result.append({**turn, "role": "agent_internal_trigger"})
                continue

            log = call_log[call_idx] if call_idx < len(call_log) else None
            call_idx += 1

            if log:
                stages = log.get("stages")
                if stages:
                    for stage in stages:
                        _emit_stage(result, stage, meta, stage_suffix=f"__{stage['stage']}")
                else:
                    _emit_stage(result, log, meta)
            # ── user_response ─────────────────────────────────────────────────
            resp_turn = dict(turn)
            resp_turn["role"] = "user_response"
            result.append(resp_turn)

        elif role == "system":
            result.append({"role": "agent_prompt_system",
                           "content": turn.get("content", ""), **meta})

        elif role == "assistant":
            result.append({"role": "agent_response",
                           "content": turn.get("content", ""), **meta})

        else:
            # image_output, image_ref, or any future roles — pass through unchanged
            result.append(turn)

    return result
