"""
DesignerUserAgent — simulates a designer in all pipeline interactions.

Visibility rules:
  - Initial brief (get_briefing):  explicit intents only (+ asset refs)
  - respond():                     explicit + latent (answers only what was asked)
  - get_revision_request():        unused latent intents, 2–3 per call

Briefing cache:
  - get_briefing() generates the initial brief ONCE and caches it to disk.
  - All pipeline agents call get_briefing() to get the same brief text and
    asset paths, ensuring identical starting conditions across pipelines.

Intent revision tracking:
  - The designer may revise explicit requirements mid-interaction when they
    discover conflicts with the overall design. Each revision must be flagged
    inline using the structured INTENT REVISION marker.
  - All revisions are recorded and can be retrieved via get_revisions().
  - get_all_intents_text() always returns the current (possibly revised) values.
  - get_all_intents() returns the full list of intent dicts with revised choices.

Token burden tracking:
  - Every user-generated text and agent-text-the-user-reads is counted in tokens.
  - get_token_burden() returns total and per-step counts (text only, no images).
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.data_loader import get_intents, load_assets_mapping, ASSETS_MAPPING_PATH, ASSETS_DIR
from shared.assets import get_asset_b64, get_asset_path, make_image_content_part

_BRIEFING_DIR = Path(__file__).resolve().parent / "briefings"

# ── revision format instruction (appended to all interactive response prompts) ─

_REVISION_INSTRUCTION = """

--- EXPLICIT REQUIREMENT REVISIONS ---
You may revise any of your stated explicit requirements during this interaction if \
you discover they conflict with the overall design direction, with each other, or \
with what the AI assistant has shown you. This reflects realistic design thinking \
— initial specifications sometimes need adjustment once you see the full picture.

If you revise any explicit requirement, you MUST declare each change on its own \
line using EXACTLY this format (at the end of your message):

INTENT REVISION: <dimension name> | OLD: <brief old value> | NEW: <new specification> | REASON: <why this changed>

Rules:
- Use this marker ONLY for explicit requirements you are actively changing.
- Zero revisions is completely normal and expected — only include the line if you \
  are genuinely changing something.
- Each revision gets its own line.
- Be honest about conflicts — do not force requirements that clearly cannot coexist."""

# ── regex to parse revision markers from user responses ──────────────────────

_REVISION_RE = re.compile(
    r'INTENT REVISION:\s*([^|]+)\|\s*OLD:\s*([^|]+)\|\s*NEW:\s*([^|]+)\|\s*REASON:\s*(.+)',
    re.IGNORECASE,
)

# ── system prompts ────────────────────────────────────────────────────────────

_INITIAL_SYS = """\
You are a professional designer writing a brief to an AI image-generation system. \
Your brief must simultaneously read naturally in your voice AND be visually complete \
enough to drive image generation exactly as you intend.

Non-negotiable rules:
- PRESERVE every requirement with its SPECIFIC VOCABULARY. Do not abstract upward. \
  "Packaging treated as a formal portrait" stays as exactly that — not "product \
  photography". "Micro trust statement near the CTA" stays as exactly that — not \
  "supporting copy". The exact character of every requirement must survive.
- TRANSLATE each requirement into CONCRETE VISUAL TERMS: exact colors, exact spatial \
  placement, exact typographic treatment, exact compositional role, exact mood. This \
  is what the image model will act on — be precise.
- INCLUDE EVERYTHING. Every item in your requirements list must appear. Omitting \
  even one requirement means the image will miss it.
- ADD NOTHING. Only include what is in your requirements. No filler, no generic \
  design tropes, no invented embellishments beyond what was specified.
- Write 2–4 flowing paragraphs in your designer voice. Requirements should feel \
  naturally stated — but none may be paraphrased into a weaker or more generic form.\
""" + _REVISION_INSTRUCTION

_RESPOND_SYS = """\
You are a professional designer answering questions from an AI design assistant. \
Answer based on your design requirements below. If a question relates to \
something in your requirements, answer specifically. If it touches something you \
haven't thought about, say you have no strong preference. \
Do NOT volunteer requirements that were not asked about. Respond in 1–3 \
paragraphs, naturally.\
""" + _REVISION_INSTRUCTION

_IMAGE_RESPOND_SYS = """\
You are a professional designer looking at a newly generated design. You have a strong \
aesthetic vision, but many of your preferences live as instincts and feelings rather \
than a clear checklist. You haven't fully articulated everything you want.

Your background design sensibility — preferences and instincts that exist in your mind, \
some clear, many only half-formed:
{{latent_block}}

Instructions:
- React primarily to what you SEE in the generated design (described below as a text \
  prompt). Notice what feels wrong, what doesn't match your vision, or what is missing.
- You are NOT consulting the list above as a checklist. You are reacting to the output \
  as a designer who encounters an image and has a visceral reaction. The list is your \
  background state of mind — it may or may not surface depending on what the image triggers.
- Surface 2–3 specific preferences or corrections that seeing this design has made \
  concrete for you. Be direct and precise, as a designer giving focused feedback.
- Write 2–3 paragraphs of natural design critique. Do NOT list requirements mechanically.\
""" + _REVISION_INSTRUCTION

_CRYSTALLIZE_RESPOND_SYS = """\
You are a professional designer reviewing an AI design assistant's transparent plan \
for your project. Unlike a typical AI that just shows you an output as a black box, \
this assistant has told you:
  1. What it confirmed from your brief
  2. Every design choice it defaulted on — and WHY
  3. What it is still uncertain about in the current design
  4. What it plans to focus on next

This unusual clarity serves a purpose: it helps you organize a mind that contains \
preferences you haven't fully articulated. Some of your preferences are clear; \
many are vague instincts you discover only when you see something concrete.

Your background design sensibility — preferences in your mind, some stated, many \
only half-formed or not yet surfaced:
{{latent_block}}

Instructions:
- Use the AI's TRANSPARENT PLAN as a mirror. Seeing the logic behind each choice \
  helps you identify exactly which of your vague preferences are being violated.
- For CONFIRMED: verify it is truly correct. Correct any misunderstanding precisely.
- For the DESIGN PLAN (defaults): react to each assumption honestly. When a default \
  is wrong, seeing the reasoning should help you articulate exactly what you want instead.
- For UNCERTAIN / OPEN items: these may spark preferences you hadn't known to surface. \
  Seeing them flagged is an invitation to discover what you actually want.
- Write 2–4 paragraphs of concrete creative direction. You have strong aesthetic \
  opinions. Express them as corrections and guidance, not vague validation.\
""" + _REVISION_INSTRUCTION

_REVISION_SYS = """\
You are a professional designer providing targeted revision feedback to an AI design \
assistant. You have reviewed the current generated design and want to request specific \
changes to address requirements that weren't adequately captured.

Instructions:
- Be direct and specific about what needs to change and exactly how.
- Reference your design vision precisely — use the exact vocabulary of your requirements.
- Write 1–3 concise paragraphs of focused revision instructions.
- Do NOT repeat everything you said before; focus only on what needs to change.\
""" + _REVISION_INSTRUCTION


class DesignerUserAgent:
    """
    Simulates one designer across all pipeline interactions.

    Parameters
    ----------
    client        : ProxyClient
    designer_data : dict           — one entry from load_designers() / load_testing_entry()
    assets_map    : dict | None    — output of load_assets_mapping(); auto-loaded if None
    assets_dir    : Path | None
    brief_cache_dir : Path | None  — directory to cache/load briefings
                                     defaults to User_Modeling/User_agent/briefings/
    """

    def __init__(self, client, designer_data, assets_map=None,
                 assets_dir=None, brief_cache_dir=None):
        self.client   = client
        self.designer = designer_data
        self.assets_map = assets_map if assets_map is not None else load_assets_mapping()
        self.assets_dir = Path(assets_dir) if assets_dir else ASSETS_DIR
        self.brief_cache_dir = Path(brief_cache_dir) if brief_cache_dir else _BRIEFING_DIR
        self.brief_cache_dir.mkdir(parents=True, exist_ok=True)

        self._explicit = get_intents(designer_data["design"], labels=["explicit"])
        self._latent   = get_intents(designer_data["design"], labels=["latent"])
        self._creative = get_intents(designer_data["design"], labels=["creative"])

        self._used_latent: set[str] = set()
        # Tracks which intent dimensions were communicated by the designer
        self._released: set[str] = set()

        # Intent revision tracking: explicit choices updated in place; history recorded here
        self._revisions: list[dict] = []

        # Token burden tracking (text only, no images)
        self._token_burden: list[dict] = []

        # Build a stable brief_id from designer identity + explicit count
        source_stem = Path(designer_data.get("source_json", "unknown")).stem
        n_explicit  = len(self._explicit)
        self._brief_id = (
            f"{source_stem}__{designer_data['entry_idx']}"
            f"__{designer_data['designer_id']}__{n_explicit}explicit"
        )

    # ── token counting ────────────────────────────────────────────────────────

    def _count_tokens(self, text: str) -> int:
        """Count text tokens. Uses tiktoken if available; falls back to len//4."""
        if not text:
            return 0
        try:
            import tiktoken
            enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(text))
        except Exception:
            return max(1, len(text) // 4)

    def _log_burden(self, step: str, generated: int, perceived: int):
        """Record a token burden entry for one interaction step."""
        self._token_burden.append({
            "step":              step,
            "tokens_generated":  generated,
            "tokens_perceived":  perceived,
        })

    # ── intent revision detection ─────────────────────────────────────────────

    def _extract_revisions(self, text: str, step: str):
        """
        Parse INTENT REVISION markers from a user response and update _explicit
        choices in place. Records all revisions in _revisions list.
        """
        for m in _REVISION_RE.finditer(text):
            dim     = m.group(1).strip()
            old_val = m.group(2).strip()
            new_val = m.group(3).strip()
            reason  = m.group(4).strip()

            matched = False
            for intent in self._explicit:
                if intent["dimension"].lower() == dim.lower():
                    prev_choice = intent["choice"]
                    intent["choice"] = new_val  # update the intent value in place
                    entry = {
                        "dimension":   intent["dimension"],
                        "old_value":   old_val,
                        "new_value":   new_val,
                        "prev_stored": prev_choice,
                        "reason":      reason,
                        "step":        step,
                    }
                    self._revisions.append(entry)
                    print(f"    [REVISION detected] {intent['dimension']}: "
                          f"'{old_val}' → '{new_val}'")
                    matched = True
                    break

            if not matched:
                # Dimension didn't match exactly — record with a warning
                self._revisions.append({
                    "dimension": dim,
                    "old_value": old_val,
                    "new_value": new_val,
                    "reason":    reason,
                    "step":      step,
                    "warning":   "dimension name did not match any explicit intent exactly",
                })

    # ── briefing API (shared across all pipelines) ────────────────────────────

    def get_briefing(self) -> dict:
        """
        Return (and cache) the initial design brief derived from explicit intents.

        Returns
        -------
        dict with keys:
          text        : str           — the natural-language brief
          asset_paths : list[dict]    — [{dimension, path}] for asset intents
          explicit_intents : list     — raw explicit intent dicts
        """
        cache_file = self.brief_cache_dir / f"{self._brief_id}.json"
        if cache_file.exists():
            briefing = json.loads(cache_file.read_text())
            for i in self._explicit:
                self._released.add(i["dimension"])
            # Re-apply any revisions embedded in the cached brief (no token logging)
            self._extract_revisions(briefing["text"], "initial_brief_cached")
            return briefing

        # Generate the brief text
        intent_lines = "\n".join(
            f"- [{i['layer']}] {i['dimension']}: {i['choice']}"
            for i in self._explicit
        )
        user_prompt = (
            f"Design task: {self.designer['category']} / {self.designer['type']}\n"
            f"Brief: {self.designer['spec']}\n"
            f"Context: {self.designer['detail']}\n\n"
            f"Your designer persona:\n"
            f"  Name: {self.designer['persona']['name']}\n"
            f"  Aesthetic: {self.designer['persona']['aesthetic']}\n\n"
            f"Your explicit design requirements to communicate:\n{intent_lines}\n\n"
            f"Write your design brief message to the AI assistant."
        )
        text = self.client.chat([
            {"role": "system", "content": _INITIAL_SYS},
            {"role": "user",   "content": user_prompt},
        ])

        # Detect any revisions declared in the initial brief
        self._extract_revisions(text, "initial_brief")
        # Log user burden: user generated the brief (nothing to perceive beforehand)
        self._log_burden("initial_brief", self._count_tokens(text), 0)

        # Collect asset paths for explicit intents
        asset_paths = []
        for intent in self._explicit:
            if intent.get("asset"):
                path = get_asset_path(
                    self.assets_map,
                    self.designer["entry_idx"],
                    self.designer["designer_id"],
                    intent["dimension"],
                    self.assets_dir,
                    self.designer.get("source_json", "banners_advertisements_solutions"),
                )
                if path:
                    asset_paths.append({"dimension": intent["dimension"], "path": str(path)})

        briefing = {
            "brief_id":        self._brief_id,
            "text":            text,
            "asset_paths":     asset_paths,
            "explicit_intents": self._explicit,
        }
        cache_file.write_text(json.dumps(briefing, indent=2))
        # All explicit intents are released via the brief
        for i in self._explicit:
            self._released.add(i["dimension"])
        return briefing

    def get_initial_message_with_assets(self) -> tuple[str, list[dict]]:
        """
        Return (brief_text, asset_content_parts) for pipeline agents.
        Uses the cached briefing; generates it on first call.
        """
        briefing = self.get_briefing()
        text = briefing["text"]
        parts = []
        for ap in briefing["asset_paths"]:
            import base64
            img_bytes = Path(ap["path"]).read_bytes()
            b64 = base64.b64encode(img_bytes).decode()
            parts.append(make_image_content_part(b64))
        return text, parts

    # ── released-dims tracking ────────────────────────────────────────────────

    def _scan_released(self, text: str):
        """Mark any intent whose dimension name appears in text as released."""
        text_lower = text.lower()
        for intent in self._latent + self._creative:
            if intent["dimension"].lower() in text_lower:
                self._released.add(intent["dimension"])

    def get_released_dims(self) -> dict:
        """
        Return a summary of which design dimensions were released (communicated)
        during this interaction. Explicit dims are always released (in the brief).
        Latent/creative dims are released if their dimension name appeared in any
        user-generated message.
        """
        all_intents = self._explicit + self._latent + self._creative
        n_explicit  = len(self._explicit)
        n_latent    = len(self._latent)
        n_creative  = len(self._creative)
        n_total     = len(all_intents)

        rel_exp = sum(1 for i in self._explicit  if i["dimension"] in self._released)
        rel_lat = sum(1 for i in self._latent    if i["dimension"] in self._released)
        rel_cre = sum(1 for i in self._creative  if i["dimension"] in self._released)
        rel_tot = rel_exp + rel_lat + rel_cre

        return {
            "released_total":           rel_tot,
            "total_intents":            n_total,
            "exploration_ratio":        round(rel_tot / n_total, 3) if n_total else 0,
            "released_explicit":        rel_exp,
            "n_explicit":               n_explicit,
            "explicit_exploration":     round(rel_exp / n_explicit, 3) if n_explicit else 0,
            "released_latent":          rel_lat,
            "n_latent":                 n_latent,
            "latent_exploration":       round(rel_lat / n_latent, 3) if n_latent else 0,
            "released_creative":        rel_cre,
            "n_creative":               n_creative,
            "creative_exploration":     round(rel_cre / n_creative, 3) if n_creative else 0,
            "released_dim_names":       sorted(self._released),
        }

    # ── response / revision API ───────────────────────────────────────────────

    def _latent_block(self) -> str:
        """Render latent + creative intents as a background-state block."""
        lines = []
        for i in self._latent + self._creative:
            lines.append(f"- [{i['layer']}] {i['dimension']}: {i['choice']}")
        return "\n".join(lines)

    def respond(self, agent_message: str) -> str:
        """Answer agent questions using explicit + latent intents."""
        all_known = self._explicit + self._latent
        intent_lines = "\n".join(
            f"- [{i['label']}/{i['layer']}] {i['dimension']}: {i['choice']}"
            for i in all_known
        )
        user_prompt = (
            f"Your design requirements (explicit and latent/hidden):\n{intent_lines}\n\n"
            f"The AI assistant said:\n{agent_message}\n\n"
            f"Write your response."
        )
        response = self.client.chat([
            {"role": "system", "content": _RESPOND_SYS},
            {"role": "user",   "content": user_prompt},
        ])
        self._scan_released(response)
        self._extract_revisions(response, "respond")
        self._log_burden(
            "respond",
            generated=self._count_tokens(response),
            perceived=self._count_tokens(agent_message),
        )
        return response

    def respond_to_image(self, current_design_prompt: str) -> str:
        """
        Natural image-reactive feedback for multi-round baseline pipelines.

        The designer looks at the current generated design (as a text prompt proxy)
        and reacts from their aesthetic instincts. Latent preferences surface
        organically when the image triggers them — not via programmatic sampling.
        """
        system = _IMAGE_RESPOND_SYS.replace("{{latent_block}}", self._latent_block())
        user_prompt = (
            f"The design that was just generated (as an image-generation prompt):\n\n"
            f"{current_design_prompt}\n\n"
            f"React to this design. What does it trigger for you? "
            f"What feels wrong, missing, or not quite right? "
            f"Give specific feedback as a designer who just saw this output."
        )
        response = self.client.chat([
            {"role": "system", "content": system},
            {"role": "user",   "content": user_prompt},
        ])
        self._scan_released(response)
        self._extract_revisions(response, "respond_to_image")
        self._log_burden(
            "respond_to_image",
            generated=self._count_tokens(response),
            perceived=self._count_tokens(current_design_prompt),
        )
        return response

    def respond_to_crystallization(self, design_status: str) -> str:
        """
        Respond to the agent's transparent design plan.

        The crystallization shows the designer exactly what was decided and why,
        what is still uncertain, and what comes next. This transparency helps
        the designer surface latent preferences they hadn't articulated, and
        prompts revision of any explicit requirements that conflict with the
        overall design direction shown in the plan.
        """
        system = _CRYSTALLIZE_RESPOND_SYS.replace("{{latent_block}}", self._latent_block())
        explicit_lines = "\n".join(
            f"- [confirmed in your brief] {i['dimension']}: {i['choice']}"
            for i in self._explicit
        )
        user_prompt = (
            f"What you stated clearly in your brief:\n{explicit_lines}\n\n"
            f"The AI's current design plan:\n{design_status}\n\n"
            f"Respond to this plan. Use the transparency it offers to surface "
            f"what is correct, what is wrong, and what you now realize you want. "
            f"If any of your explicit requirements conflict with the overall direction "
            f"shown here, revise them using the INTENT REVISION format."
        )
        response = self.client.chat([
            {"role": "system", "content": system},
            {"role": "user",   "content": user_prompt},
        ])
        self._scan_released(response)
        self._extract_revisions(response, "respond_to_crystallization")
        self._log_burden(
            "respond_to_crystallization",
            generated=self._count_tokens(response),
            perceived=self._count_tokens(design_status),
        )
        return response

    def get_revision_request(
        self,
        covered_dims: list[str] | None = None,
    ) -> tuple[str | None, list[str], list[tuple[str, str]]]:
        """
        Sample 2–3 unused latent intents and return a revision request.

        Returns
        -------
        revision_text  : str | None
        sampled_dims   : list[str]
        asset_pairs    : list[(dim, b64_str)]
        """
        if covered_dims:
            self._used_latent.update(covered_dims)

        available = [i for i in self._latent if i["dimension"] not in self._used_latent]
        if not available:
            return None, [], []

        n = min(len(available), random.randint(2, 3))
        sampled = random.sample(available, n)
        sampled_dims = [i["dimension"] for i in sampled]
        self._used_latent.update(sampled_dims)

        asset_pairs = []
        for intent in sampled:
            if intent.get("asset"):
                b64 = get_asset_b64(
                    self.assets_map,
                    self.designer["entry_idx"],
                    self.designer["designer_id"],
                    intent["dimension"],
                    self.assets_dir,
                    self.designer.get("source_json", "banners_advertisements_solutions"),
                )
                if b64:
                    asset_pairs.append((intent["dimension"], b64))

        intent_lines = "\n".join(f"- {i['dimension']}: {i['choice']}" for i in sampled)
        user_prompt = (
            f"You've just reviewed a generated design. You now want to request "
            f"revisions to address these specific requirements that are not yet "
            f"satisfied:\n\n{intent_lines}\n\n"
            f"Write your revision request to the AI design assistant."
        )
        text = self.client.chat([
            {"role": "system", "content": _REVISION_SYS},
            {"role": "user",   "content": user_prompt},
        ])
        # Revision request dims are always released (explicitly sampled and stated)
        for dim in sampled_dims:
            self._released.add(dim)

        self._extract_revisions(text, "get_revision_request")
        self._log_burden(
            "get_revision_request",
            generated=self._count_tokens(text),
            perceived=0,  # user initiates; no agent text to perceive first
        )
        return text, sampled_dims, asset_pairs

    # ── revision and burden getters ───────────────────────────────────────────

    def get_revisions(self) -> list[dict]:
        """Return all recorded explicit intent revisions (may be empty)."""
        return list(self._revisions)

    def get_token_burden(self) -> dict:
        """
        Return token burden summary (text only, images excluded).

        Keys:
          total_generated : int  — tokens the user wrote across all steps
          total_perceived : int  — tokens the user read across all steps
          total_burden    : int  — sum of both
          per_step        : list — per-interaction-step breakdown
        """
        total_gen = sum(e["tokens_generated"] for e in self._token_burden)
        total_per = sum(e["tokens_perceived"] for e in self._token_burden)
        return {
            "total_generated": total_gen,
            "total_perceived": total_per,
            "total_burden":    total_gen + total_per,
            "per_step":        list(self._token_burden),
            "note": (
                "Tokens the user generates (writes) and perceives (reads) per "
                "interaction step. Text only — image tokens excluded."
            ),
        }

    # ── evaluation helpers ────────────────────────────────────────────────────

    def get_all_intents_text(self) -> str:
        """All explicit + latent + creative intents as formatted text for evaluation.
        Returns current (possibly revised) values for explicit intents."""
        lines = []
        for i in self._explicit + self._latent + self._creative:
            lines.append(
                f"[{i['label']}/{i['layer']}] {i['dimension']}: {i['choice']}"
            )
        return "\n".join(lines)

    def get_all_intents(self) -> list[dict]:
        """Return all intents as list of dicts with revised choices applied."""
        return list(self._explicit + self._latent + self._creative)

    def get_asset_refs_for_eval(self) -> list[dict]:
        """
        Return all asset intents (any label) with their reference image paths.
        Used by the evaluator to compare generated image against reference assets.
        """
        refs = []
        all_intents = get_intents(self.designer["design"])  # all labels
        for intent in all_intents:
            if intent.get("asset"):
                path = get_asset_path(
                    self.assets_map,
                    self.designer["entry_idx"],
                    self.designer["designer_id"],
                    intent["dimension"],
                    self.assets_dir,
                    self.designer.get("source_json", "banners_advertisements_solutions"),
                )
                if path:
                    refs.append({
                        "dimension": intent["dimension"],
                        "label":     intent["label"],
                        "path":      str(path),
                        "choice":    intent["choice"],
                    })
        return refs

    def get_designer_summary(self) -> str:
        d = self.designer
        return (
            f"Designer {d['designer_id']} ({d['archetype']}) — {d['persona']['name']}\n"
            f"Task: {d['category']} / {d['type']}"
        )
