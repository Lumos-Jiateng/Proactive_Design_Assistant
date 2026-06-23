"""Shared configuration and defaults for all agents."""
import os
from pathlib import Path
from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parents[1]

# Load from project-root .env first, then any caller-local .env
load_dotenv(_ROOT / ".env")

PRIMARY_ENDPOINT = "https://pluto-prod-hawang-llm-proxy-2026-0-0-4000.or2.colligo.dev"
MIRROR_ENDPOINT  = "https://pluto-prod-hawang-llm-proxy-2026-2-0-4000.or2.colligo.dev"

TEXT_MODEL  = "gpt-5.4"
IMAGE_MODEL = "gemini-3-pro-image-preview"
EVAL_MODEL  = "gpt-5.4"   # multimodal, used by evaluator

LLM_PROXY_API_KEY = os.environ.get("LLM_PROXY_API_KEY", "")

# Data paths (absolute)
DATA_JSON      = _ROOT / "User_Modeling" / "profiling" / "banners_advertisements_solutions.json"
ASSETS_MAPPING = _ROOT / "User_Modeling" / "profiling" / "assets_generation" / "mapping.json"
ASSETS_DIR     = _ROOT / "User_Modeling" / "profiling" / "assets_generation"

MAX_ENTRIES = 6   # first 6 entries = 30 designers
