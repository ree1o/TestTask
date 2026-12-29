import os
from pathlib import Path

MODEL = os.getenv("LLM_MODEL", "")
KEY = os.getenv("LLM_API_KEY", "")
BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
CACHE_ONLY = os.getenv("LLM_CACHE_ONLY", "false").lower() == "true"
CACHE = Path(os.getenv("CACHE_DIR", "data/cache"))
