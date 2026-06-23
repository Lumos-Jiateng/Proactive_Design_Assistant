import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

PRIMARY_ENDPOINT = "https://pluto-prod-hawang-llm-proxy-2026-0-0-4000.or2.colligo.dev"
MIRROR_ENDPOINT  = "https://pluto-prod-hawang-llm-proxy-2026-2-0-4000.or2.colligo.dev"

TEXT_MODEL  = "gemini-2.5-flash"
IMAGE_MODEL = "gemini-3-pro-image-preview"

LLM_PROXY_API_KEY = os.environ.get("LLM_PROXY_API_KEY", "")
