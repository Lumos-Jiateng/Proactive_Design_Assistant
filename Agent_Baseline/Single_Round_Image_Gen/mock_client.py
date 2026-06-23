import base64

# 1×1 transparent PNG
_MOCK_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    "+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


class MockClient:
    text_model  = "mock-text"
    image_model = "mock-image"

    def chat(self, messages, model=None):
        last = (messages[-1].get("content", "") if messages else "")[:100]
        return f"[MOCK] Vibrant editorial poster design: {last}..."

    def generate_image(self, prompt, model=None):
        return _MOCK_PNG
