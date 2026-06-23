import os
from pathlib import Path
from dotenv import load_dotenv

_here = Path(__file__).parent
# Local .env first, then fall back to the shared Agent_Baseline one
load_dotenv(_here / ".env")
if not os.environ.get("LLM_PROXY_API_KEY"):
    load_dotenv(_here / "../../Agent_Baseline/Single_Round_Image_Gen/.env")

PRIMARY_ENDPOINT = "https://pluto-prod-hawang-llm-proxy-2026-0-0-4000.or2.colligo.dev"
MIRROR_ENDPOINT  = "https://pluto-prod-hawang-llm-proxy-2026-2-0-4000.or2.colligo.dev"

# Fast model for role-player contributions; stronger model for enumerate + merge
FAST_MODEL   = "gpt-5.4"
STRONG_MODEL = "gpt-5.4"

LLM_PROXY_API_KEY = os.environ.get("LLM_PROXY_API_KEY", "")
