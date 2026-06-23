import json
from pathlib import Path

# Field names used in design_taxonomy.json — update here if schema changes
LIST_KEYS    = ("taxonomy",)          # top-level wrapper keys to unwrap
TYPE_LIST    = "types"                # key holding the list of design types
SPEC_LIST    = "specifications"       # key holding the list of specs inside a type
SPEC_FIELD   = "spec"                 # short spec title
DETAIL_FIELD = "detail"               # long brief / challenge description


def load_queries(taxonomy_path):
    """Return a flat list of dicts, one per specification entry."""
    raw = json.loads(Path(taxonomy_path).read_text())

    # Unwrap {"taxonomy": [...]} → [...]
    for key in LIST_KEYS:
        if isinstance(raw, dict) and key in raw:
            raw = raw[key]
            break

    queries = []
    for cat_entry in raw:
        category = cat_entry.get("category", "")
        for type_entry in cat_entry.get(TYPE_LIST, []):
            type_name = type_entry.get("type", "")
            for spec_entry in type_entry.get(SPEC_LIST, []):
                queries.append({
                    "category": category,
                    "type":     type_name,
                    "spec":     spec_entry.get(SPEC_FIELD, ""),
                    "detail":   spec_entry.get(DETAIL_FIELD, ""),
                })
    return queries


def get_query(taxonomy_path, index):
    queries = load_queries(taxonomy_path)
    n = len(queries)
    if not (0 <= index < n):
        raise IndexError(f"Index {index} out of range — taxonomy has {n} entries (0–{n - 1})")
    return queries[index]
