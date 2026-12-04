"""Central configuration and logging setup for Vektor."""

import logging
import os
from pathlib import Path
from dotenv import load_dotenv

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"
DATA_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# Model defaults
DEFAULT_CHAT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "models/gemini-embedding-001"
DEFAULT_TEMPERATURE = 0.2


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure a clean logger for Vektor."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        force=True,
    )
    return logging.getLogger("vektor")


def load_api_key() -> str:
    """Load GEMINI_API_KEY from .env, environment, or Google Colab Secrets."""
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    if not api_key:
        try:
            from google.colab import userdata
            api_key = userdata.get("GEMINI_API_KEY")
            if api_key:
                os.environ["GEMINI_API_KEY"] = api_key
        except Exception:
            pass

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY not found. Set it in Colab Secrets or a .env file."
        )
    return api_key
