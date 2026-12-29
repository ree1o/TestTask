import json
from pathlib import Path

import httpx
import pytest
from sqlalchemy import select
from backend import config, llm
from backend.models import Mention
from backend.schemas import Publication


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setattr(config, "PROVIDER", "ollama")
    monkeypatch.setattr(config, "MODEL", "qwen3.5:4b")
    monkeypatch.setattr(config, "KEY", "")
    monkeypatch.setattr(config, "BASE_URL", llm.LOCAL_URL)
    monkeypatch.setattr(config, "CACHE_ONLY", False)
    monkeypatch.setattr(config, "REUSE_GROQ", False)


def test_local_contract(local, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CACHE", tmp_path)
    doc = Publication.model_validate(json.loads(Path("fixtures/publications.json").read_text(encoding="utf8"))[0])

    def post(url, **kwargs):
        assert url == "http://localhost:11434/v1/chat/completions"
        assert "headers" not in kwargs
        body = kwargs["json"]
        assert body["temperature"] <= .2
        assert body["reasoning_effort"] == "none"
        assert body["response_format"]["json_schema"]["strict"]
        return httpx.Response(200, request=httpx.Request("POST", url), json={"choices": [
            {"finish_reason": "stop", "message": {"content": '{"mentions":[]}'}}]})

    monkeypatch.setattr(httpx, "post", post)
    key, _ = llm.extract(doc, llm.ChatProvider())
    assert llm.provenance(key)["model"] == config.MODEL
    monkeypatch.setattr(config, "CACHE_ONLY", True)
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: pytest.fail("network"))
    assert llm.extract(doc, llm.ChatProvider())[0] == key
    monkeypatch.setattr(config, "MODEL", "other")
    with pytest.raises(llm.ExtractionError, match="cache_miss"):
        llm.extract(doc, llm.ChatProvider())


def test_groq_precedence(local, monkeypatch):
    monkeypatch.setattr(config, "CACHE", Path("responses"))
    monkeypatch.setattr(config, "CACHE_ONLY", True)
    monkeypatch.setattr(config, "REUSE_GROQ", True)
    doc = Publication.model_validate(json.loads(Path("documents.json").read_text(encoding="utf8"))[2])
    provider = llm.ChatProvider()
    key, _ = llm.extract(doc, provider)
    assert llm.provenance(key)["provider"] == "groq"
    monkeypatch.setattr(config, "REUSE_GROQ", False)
    other, _ = llm.extract(doc, provider)
    assert other != key and llm.provenance(other)["provider"] == "ollama"


def test_combined_replay_on_clean_db(local, monkeypatch, tmp_path):
    from backend.api import create_app
    from backend.db import database
    from fastapi.testclient import TestClient

    monkeypatch.setattr(config, "CACHE", Path("responses"))
    monkeypatch.setattr(config, "CACHE_ONLY", True)
    monkeypatch.setattr(config, "REUSE_GROQ", True)
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: pytest.fail("unexpected network"))
    database_factory = database(f"sqlite:///{tmp_path}/fresh.db")
    with TestClient(create_app(database_factory)) as api:
        def upload():
            return api.post("/import", files={"file": Path("documents.json").read_bytes()}).json()

        first = upload()
        assert first["processed"] + first["partial"] == 49
        assert first["failed"] == 0
        assert upload()["skipped"] == 49
        assert api.get("/mentions/1").json()["extraction"]["provider"] == "groq"
        assert api.get("/corpus").json() == {
            "total": 49, "done": first["processed"], "partial": first["partial"], "failed": 0
        }
        # Search normalization must not rewrite the original surface form or its quote.
        inflected = api.get("/mentions/unresolved", params={"name": "Алия"}).json()
        inflected_match = next(row for row in inflected
                               if row["name"] == "Алие" and row["normalized_name"] == "Алия")
        assert "спасибо Алие" in inflected_match["quote"]
        card = api.get("/mentions/" + str(inflected_match["id"])).json()
        assert card["name"] == "Алие" and card["normalized_name"] == "Алия"
        with database_factory() as db:
            p48_mention_id = db.scalar(select(Mention.id).where(Mention.document_id == "p48"))
        p48 = api.get("/mentions/" + str(p48_mention_id)).json()
        assert any(claim["value"] == "руководитель" and "руководителем" in claim["quote"]
                   for claim in p48["claims"])
        with database_factory() as db:
            mention_ids = list(db.scalars(select(Mention.id)))
        origins = {api.get("/mentions/" + str(mention_id)).json()["extraction"]["provider"]
                   for mention_id in mention_ids}
        assert origins == {"groq", "ollama"}
