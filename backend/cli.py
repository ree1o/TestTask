"""Run from the project root with python -m backend.cli."""
import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume sequential publication extraction")
    parser.add_argument("file", type=Path, nargs="?", default=Path("documents.json"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--index-cache", action="store_true")
    parser.add_argument("--env-file", default=".env")
    args = parser.parse_args()
    if args.offline and args.env_file == ".env" and not Path(".env").exists():
        args.env_file = ".env.example"
    load_dotenv(args.env_file)
    if args.offline:
        os.environ["LLM_CACHE_ONLY"] = "true"
        os.environ["LLM_API_KEY"] = ""

    from . import config
    from .db import Base, sessions
    from .llm import ChatProvider
    from .migrations import upgrade
    from .services import import_batch

    config.INDEX_CACHE = args.index_cache
    items = json.loads(args.file.read_text(encoding="utf-8-sig"))
    if not isinstance(items, list):
        parser.error("Expected an array")
    provider = ChatProvider()
    Path("data").mkdir(exist_ok=True)
    engine = sessions.kw["bind"]
    Base.metadata.create_all(engine)
    upgrade(engine)
    with sessions() as db:
        stats = import_batch(db, items, provider)
        print(stats.model_dump_json())
        print(f"provider={config.PROVIDER} model={config.MODEL} tokens={provider.tokens}")
    engine.dispose()
    if stats.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
