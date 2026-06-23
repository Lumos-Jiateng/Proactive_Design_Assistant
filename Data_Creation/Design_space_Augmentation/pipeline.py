"""Core enumerate → augment → merge pipeline."""

import json
import re
import time
from pathlib import Path

from config import STRONG_MODEL, FAST_MODEL
from prompts import (
    ENUMERATE_SYSTEM, ENUMERATE_USER,
    AUGMENT_SYSTEM,   AUGMENT_USER,
    MERGE_SYSTEM,     MERGE_USER,
)
from roles import ROLES


# ---------------------------------------------------------------------------
# JSON extraction helpers
# ---------------------------------------------------------------------------

def extract_json(text: str) -> dict:
    """Pull the first complete JSON object out of an LLM response."""
    # Strip markdown code fences
    text = re.sub(r"```(?:json)?\s*", "", text).strip().rstrip("`").strip()
    # Find outer braces
    start = text.find("{")
    end   = text.rfind("}") + 1
    if start == -1 or end == 0:
        raise ValueError(f"No JSON object found in LLM response (first 300 chars):\n{text[:300]}")
    return json.loads(text[start:end])


def _space_stats(space: dict) -> tuple[int, int, int]:
    """Return (num_groups, num_dimensions, num_choices)."""
    groups = sum(1 for v in space.values() if isinstance(v, dict))
    dims   = sum(len(v) for v in space.values() if isinstance(v, dict))
    choices = sum(
        len(choices)
        for group in space.values() if isinstance(group, dict)
        for choices in group.values() if isinstance(choices, list)
    )
    return groups, dims, choices


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------

def enumerate_design_space(client, category: str, type_name: str) -> dict:
    """Round 0: initial design-space enumeration."""
    messages = [
        {"role": "system", "content": ENUMERATE_SYSTEM},
        {"role": "user",   "content": ENUMERATE_USER.format(
            category=category, type=type_name)},
    ]
    raw = client.chat(messages, model=STRONG_MODEL)
    return extract_json(raw)


def augment_with_role(client, role: dict, category: str, type_name: str,
                      current_space: dict) -> dict:
    """One role player's contribution (only new content)."""
    messages = [
        {"role": "system", "content": AUGMENT_SYSTEM.format(
            role_name=role["name"], role_persona=role["persona"])},
        {"role": "user",   "content": AUGMENT_USER.format(
            category=category, type=type_name,
            current_space=json.dumps(current_space, indent=2),
            role_name=role["name"])},
    ]
    raw = client.chat(messages, model=FAST_MODEL)
    try:
        result = extract_json(raw)
        # Reject non-dict results (e.g., the model returned a list)
        return result if isinstance(result, dict) else {}
    except (ValueError, json.JSONDecodeError):
        return {}


def merge_contributions(client, category: str, type_name: str, current_space: dict,
                        contributions: list, round_num: int) -> dict:
    """Merge this round's role-player contributions into the running space."""
    non_empty = [(ROLES[i], c) for i, c in enumerate(contributions) if c]
    if not non_empty:
        return current_space  # nothing to do

    contributions_text = "\n\n".join(
        f"--- Contribution {i+1} ({role['name']}) ---\n{json.dumps(contrib, indent=2)}"
        for i, (role, contrib) in enumerate(non_empty)
    )
    messages = [
        {"role": "system", "content": MERGE_SYSTEM},
        {"role": "user",   "content": MERGE_USER.format(
            category=category, type=type_name,
            current_space=json.dumps(current_space, indent=2),
            n=len(non_empty),
            contributions=contributions_text,
            round_num=round_num)},
    ]
    raw = client.chat(messages, model=STRONG_MODEL)
    try:
        merged = extract_json(raw)
        # Sanity: merged should not be smaller than current space
        _, cur_dims, cur_choices = _space_stats(current_space)
        _, new_dims, new_choices = _space_stats(merged)
        if new_choices < cur_choices * 0.9:
            print(f"  [WARN] Merge shrank space ({cur_choices}→{new_choices}); keeping current.")
            return current_space
        return merged
    except (ValueError, json.JSONDecodeError) as e:
        print(f"  [WARN] Merge JSON parse failed ({e}); keeping current space.")
        return current_space


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_pipeline(client, category: str, type_name: str, n_augment_rounds: int = 5,
                 output_dir: str = "outputs") -> dict:
    out  = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    slug = (f"{category}__{type_name}"
            .lower().replace(" ", "_").replace("/", "-").replace("&", "and"))

    # ------------------------------------------------------------------ round 0
    print(f"\n{'='*60}")
    print(f"[Round 0 / Enumerate]  {category} / {type_name}")
    t0 = time.time()
    space = enumerate_design_space(client, category, type_name)
    g, d, c = _space_stats(space)
    print(f"  → {g} groups, {d} dimensions, {c} choices  ({time.time()-t0:.1f}s)")
    _save(out / f"{slug}__round_00.json", space, category, type_name, generation=0)

    # ------------------------------------------------------------------ rounds 1..N
    for r in range(1, n_augment_rounds + 1):
        print(f"\n[Round {r} / Augment]  — {len(ROLES)} role players")
        contributions = []

        for role in ROLES:
            print(f"  ↳ {role['name']} ...", end=" ", flush=True)
            tr = time.time()
            contrib = augment_with_role(client, role, category, type_name, space)
            n_new = sum(
                len(v) if isinstance(v, list) else
                sum(len(vv) for vv in v.values() if isinstance(vv, list))
                for v in contrib.values()
            )
            print(f"{n_new} new choices  ({time.time()-tr:.1f}s)")
            contributions.append(contrib)

        print(f"  Merging ...", end=" ", flush=True)
        tm = time.time()
        space = merge_contributions(client, category, type_name, space, contributions, r)
        g, d, c = _space_stats(space)
        print(f"{g} groups, {d} dims, {c} choices  ({time.time()-tm:.1f}s)")
        _save(out / f"{slug}__round_{r:02d}.json", space, category, type_name, generation=r)

    # ------------------------------------------------------------------ final
    final_path = out / f"{slug}__final.json"
    _save(final_path, space, category, type_name, generation=n_augment_rounds, final=True)
    print(f"\nFinal: {final_path.resolve()}")
    return space


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def _save(path: Path, space: dict, category: str, type_name: str,
          generation: int, final: bool = False) -> None:
    g, d, c = _space_stats(space)
    payload = {
        "metadata": {
            "category":       category,
            "type":           type_name,
            "generation":     generation,
            "final":          final,
            "num_groups":     g,
            "num_dimensions": d,
            "num_choices":    c,
        },
        "design_space": space,
    }
    path.write_text(json.dumps(payload, indent=2))
