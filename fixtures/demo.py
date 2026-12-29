"""Offline test double for fixtures/publications.json only. Run from the project root."""
import json
from pathlib import Path

from backend import config
from backend.api import create_app
from backend.db import database
from backend.llm import ExtractionError

folder = Path(__file__).parent
example = json.loads((folder / "publications.json").read_text(encoding="utf8"))[0]


class FixtureProvider:
    def complete(self, text: str) -> str:
        if text != example["text"]:
            raise ExtractionError("cache_miss")
        return (folder / "response.json").read_text(encoding="utf8")


config.CACHE = Path("data/demo-cache")
app = create_app(database("sqlite:///data/demo.db"), FixtureProvider())
app.title = "Тестовая фикстура · офлайн"
