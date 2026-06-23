import requests
from config import PRIMARY_ENDPOINT, MIRROR_ENDPOINT, LLM_PROXY_API_KEY, FAST_MODEL


class TextClient:
    """Thin text-only wrapper around the OpenAI-compatible proxy."""

    def __init__(self, api_key: str = None, default_model: str = None):
        self.api_key       = api_key       or LLM_PROXY_API_KEY
        self.default_model = default_model or FAST_MODEL
        self._endpoints    = [PRIMARY_ENDPOINT, MIRROR_ENDPOINT]

    def chat(self, messages: list, model: str = None) -> str:
        payload = {"model": model or self.default_model, "messages": messages}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last_err = None
        for ep in self._endpoints:
            try:
                r = requests.post(
                    f"{ep}/v1/chat/completions",
                    json=payload, headers=headers, timeout=180,
                )
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
            except Exception as e:
                last_err = e
        raise RuntimeError(f"All endpoints failed: {last_err}")
