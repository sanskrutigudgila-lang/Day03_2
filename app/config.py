"""Hyperparameters and settings (see DESIGN.md, Hyperparameters)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_env() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "anthropic/claude-sonnet-5.5")

EMBED_BACKEND = os.getenv("EMBED_BACKEND", "auto")
EMBED_MODEL = os.getenv("EMBED_MODEL", "pritamdeka/S-PubMedBert-MS-MARCO")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
N_HYPOTHESES = int(os.getenv("N_HYPOTHESES", "5"))
TOP_K = int(os.getenv("TOP_K", "3"))
W_RETRIEVAL = float(os.getenv("W_RETRIEVAL", "0.5"))  # LLM weight = 1 - this
FUSION_WEIGHT = float(os.getenv("FUSION_WEIGHT", "0.5"))  # dense share in RRF
_min = os.getenv("MIN_SIMILARITY", "")
MIN_SIMILARITY = float(_min) if _min else None  # resolved per backend in store
