import json
import time
from pathlib import Path

_EXPAND_SYSTEM = """\
You are a professional graphic design prompt engineer.
Given a design brief, write a detailed, vivid image-generation prompt that:
- Describes the visual composition, layout, colour palette, typography style, and mood
- Is optimised for AI image generation (concrete and specific, not abstract)
- Includes aspect ratio / canvas hints where relevant (e.g. "square 1:1 format")
- Is 150–250 words
Output only the prompt text — no preamble, no headers."""


class SingleRoundImageAgent:
    def __init__(self, client, output_dir="outputs"):
        self.client     = client
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(self, query: dict, index: int):
        """
        1. Expand brief → detailed image-generation prompt (text model)
        2. Render prompt → image bytes (image model)
        3. Save poster_NNN.png + poster_NNN.meta.json
        Returns (png_path, meta_dict).
        """
        t0 = time.time()

        # --- Step 1: expand brief ---
        brief = (
            f"Category: {query['category']}\n"
            f"Type:     {query['type']}\n"
            f"Spec:     {query['spec']}\n"
            f"Detail:   {query['detail']}"
        )
        messages = [
            {"role": "system", "content": _EXPAND_SYSTEM},
            {"role": "user",   "content": brief},
        ]
        expanded_prompt = self.client.chat(messages)
        t1 = time.time()

        # --- Step 2: render image ---
        image_bytes = self.client.generate_image(expanded_prompt)
        t2 = time.time()

        # --- Step 3: persist ---
        stem     = f"poster_{index:03d}"
        png_path = self.output_dir / f"{stem}.png"
        meta_path = self.output_dir / f"{stem}.meta.json"

        png_path.write_bytes(image_bytes)

        meta = {
            "index":           index,
            "query":           query,
            "expanded_prompt": expanded_prompt,
            "text_model":      getattr(self.client, "text_model",  "?"),
            "image_model":     getattr(self.client, "image_model", "?"),
            "timing": {
                "expand_s": round(t1 - t0, 2),
                "render_s": round(t2 - t1, 2),
                "total_s":  round(t2 - t0, 2),
            },
        }
        meta_path.write_text(json.dumps(meta, indent=2))

        return png_path, meta
