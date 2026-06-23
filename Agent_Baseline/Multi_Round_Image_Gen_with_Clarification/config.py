import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.config import *  # noqa: F401,F403

K_VALUES = [3, 5, 8]
CLARIFICATION_ROUNDS = [1, 4, 7]
