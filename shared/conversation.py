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
