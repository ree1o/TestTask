import os
from pathlib import Path

MODEL = os.getenv("LLM_MODEL", "")
KEY = os.getenv("LLM_API_KEY", "")
BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
CACHE_ONLY = os.getenv("LLM_CACHE_ONLY", "false").lower() == "true"
CACHE = Path(os.getenv("CACHE_DIR", "data/cache"))
PROVIDER = os.getenv("LLM_PROVIDER", "auto").lower()
if PROVIDER not in {"auto", "groq", "ollama"}:
    raise ValueError("Unknown LLM_PROVIDER")
if PROVIDER == "ollama":
    BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    MODEL = MODEL or "qwen3.5:4b"
elif PROVIDER == "groq":
    BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
    MODEL = MODEL or "openai/gpt-oss-120b"
    if BASE_URL != "https://api.groq.com/openai/v1":
        raise ValueError("Check Groq endpoint")
REUSE_GROQ = os.getenv("LLM_REUSE_GROQ", "false").lower() == "true"
INDEX_CACHE = False
