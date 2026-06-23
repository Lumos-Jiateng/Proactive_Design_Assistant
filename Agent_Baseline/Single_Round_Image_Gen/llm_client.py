import base64
import re
import requests

from config import PRIMARY_ENDPOINT, MIRROR_ENDPOINT, LLM_PROXY_API_KEY, TEXT_MODEL, IMAGE_MODEL


class ProxyClient:
    def __init__(self, api_key=None, text_model=None, image_model=None):
        self.api_key    = api_key    or LLM_PROXY_API_KEY
        self.text_model  = text_model  or TEXT_MODEL
        self.image_model = image_model or IMAGE_MODEL
        self._endpoints  = [PRIMARY_ENDPOINT, MIRROR_ENDPOINT]

    def _headers(self):
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def _post(self, path, payload):
        last_err = None
        for ep in self._endpoints:
            url = ep.rstrip("/") + path
            try:
                r = requests.post(url, json=payload, headers=self._headers(), timeout=180)
                r.raise_for_status()
                return r.json()
            except Exception as e:
                last_err = e
        raise RuntimeError(f"All endpoints failed. Last: {last_err}")

    def chat(self, messages, model=None):
        payload = {"model": model or self.text_model, "messages": messages}
        data = self._post("/v1/chat/completions", payload)
        return data["choices"][0]["message"]["content"]

    def generate_image(self, prompt, model=None):
        """Returns raw PNG/image bytes."""
        model = model or self.image_model

        # Primary path: chat completions with image modality
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "modalities": ["image", "text"],
        }
        chat_data = self._post("/v1/chat/completions", payload)
        b64 = self._extract_image_b64(chat_data)
        if b64:
            return base64.b64decode(b64)

        # Fallback: images/generations endpoint (some models / proxies support this)
        try:
            payload2 = {"model": model, "prompt": prompt, "response_format": "b64_json"}
            data2 = self._post("/v1/images/generations", payload2)
            b64 = (data2.get("data") or [{}])[0].get("b64_json")
            if b64:
                return base64.b64decode(b64)
        except Exception:
            pass

        raise RuntimeError(f"No image found in response: {str(chat_data)[:400]}")

    # ------------------------------------------------------------------
    def _extract_image_b64(self, data):
        msg = (data.get("choices") or [{}])[0].get("message", {})

        # message.images[]
        # Handles: plain string, {"url": "..."}, {"image_url": {"url": "..."}, ...}
        for img in msg.get("images") or []:
            if isinstance(img, str):
                url = img
            elif isinstance(img, dict):
                url = (
                    img.get("url")
                    or (img.get("image_url") or {}).get("url", "")
                )
            else:
                url = ""
            b64 = _b64_from_data_url(url)
            if b64:
                return b64

        # message.image
        img = msg.get("image")
        if img:
            url = img if isinstance(img, str) else (img or {}).get("url", "")
            b64 = _b64_from_data_url(url)
            if b64:
                return b64

        # message.content (list of parts or plain string)
        content = msg.get("content", "")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "image_url":
                    b64 = _b64_from_data_url((part.get("image_url") or {}).get("url", ""))
                    if b64:
                        return b64
                if part.get("type") == "image":
                    raw = (part.get("source") or {}).get("data") or part.get("data", "")
                    if raw:
                        return raw
        elif isinstance(content, str):
            m = re.search(r"data:image/[^;]+;base64,([A-Za-z0-9+/=]+)", content)
            if m:
                return m.group(1)

        return None


def _b64_from_data_url(url):
    if not url:
        return None
    m = re.match(r"data:image/[^;]+;base64,(.+)", url, re.DOTALL)
    return m.group(1).strip() if m else None
