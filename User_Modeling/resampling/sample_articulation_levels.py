"""
Sample a fixed 'articulation level' per unique designer persona (by name)
across all training/testing resampled data, and cache it to
articulation_levels.json.

This is a personality trait, not a design intent: it scales how much a
designer generally volunteers/reveals and how tersely they phrase things,
uniformly across every pipeline/round. It must never override the
content-driven relation-strength logic that decides WHAT gets revealed each
round -- see user_agent.py's use of this file.

Run once (or whenever new designer personas are added to resampling/):
    python3 User_Modeling/resampling/sample_articulation_levels.py
"""
import glob
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_FILE = ROOT / "articulation_levels.json"

LEVELS = ["most_articulate", "medium_articulate", "less_articulate"]
SEED = 20260713  # fixed for reproducibility


def collect_names():
    names = set()
    for f in sorted(glob.glob(str(ROOT / "*" / "*" / "*.json"))):
        data = json.loads(Path(f).read_text())
        for entry in data:
            for ds in entry.get("designer_solutions", []):
                persona = ds.get("persona") or {}
                name = persona.get("name")
                if name:
                    names.add(name)
    return sorted(names)


def main():
    names = collect_names()
    rng = random.Random(SEED)
    mapping = {}
    for name in names:
        mapping[name] = rng.choice(LEVELS)

    OUT_FILE.write_text(json.dumps(mapping, indent=2, ensure_ascii=False, sort_keys=True))

    counts = {lvl: sum(1 for v in mapping.values() if v == lvl) for lvl in LEVELS}
    print(f"Sampled articulation levels for {len(names)} unique designer names.")
    print(f"  {counts}")
    print(f"Written -> {OUT_FILE}")


if __name__ == "__main__":
    main()
