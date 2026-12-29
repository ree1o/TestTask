import json
from datetime import date
from .evidence import assess
from .llm import provenance
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import joinedload

from .db import Base, sessions
from .llm import ChatProvider, Provider
from .models import Document, Mention, Person, Resolution
from .migrations import upgrade
from .resolution import matches, resolve
from .cards import people, profile
from .schemas import Stats
from .services import import_batch


def create_app(factory=sessions, provider: Provider | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        engine = factory.kw["bind"]
        Base.metadata.create_all(engine)
        upgrade(engine)
        with factory() as db:
            resolve(db)
        try:
            yield
        finally:
            engine.dispose()

    app = FastAPI(lifespan=lifespan)
    lock = Lock()
    client = provider or ChatProvider()

    @app.post("/import")
    def upload(file: UploadFile) -> Stats:
        try:
            items = json.load(file.file)
        except (ValueError, RecursionError):
            raise HTTPException(422, "Некорректный JSON")
        if not isinstance(items, list):
            raise HTTPException(422, "Ожидается массив публикаций")
        with lock, factory() as db:
            return import_batch(db, items, client)

    @app.get("/corpus")
    def corpus() -> dict:
        with factory() as db:
            statuses = list(db.scalars(select(Document.status)))
            return dict(total=len(statuses), done=statuses.count("done"),
                        partial=statuses.count("partial"), failed=statuses.count("failed"))

    @app.get("/mentions/unresolved")
    def mentions(name: str = "") -> list[dict]:
        query = (select(Mention).where(Mention.person_id.is_(None))
                 .options(joinedload(Mention.document))
                 .order_by(Mention.document_id, Mention.id))
        with factory() as db:
            result = []
            for m in db.scalars(query):
                issues = json.loads(m.document.error or "[]") if m.document.status == "partial" else []
                normalized = [issue.get("model_name") for issue in issues
                              if issue.get("surface") == m.name and issue.get("model_name")]
                if matches(name, m.name, True) or any(matches(name, value, True) for value in normalized):
                    result.append(dict(id=m.id, name=m.name, quote=m.quote,
                                       source=m.document.original["source"], document_id=m.document_id,
                                       normalized_name=normalized[0] if normalized else None,
                                       **db.get(Resolution, m.id).explanation))
            return result

    @app.get("/mentions/{mention_id}")
    def card(mention_id: int) -> dict:
        with factory() as db:
            m = db.get(Mention, mention_id)
            if not m:
                raise HTTPException(404, "Упоминание не найдено")
            source = m.document.original
            issues = json.loads(m.document.error or "[]") if m.document.status == "partial" else []
            normalized = next((issue.get("model_name") for issue in issues
                               if issue.get("surface") == m.name), None)
            claims = [dict(id=c.id, kind=c.kind, value=c.value, surface=c.surface, person=c.person, company=c.company,
                           period=c.period, quote=c.quote, document_id=m.document_id, url=source["url"])
                      for c in m.claims]
            conflicts = assess(claims, {m.document_id: source}, date.today())
            return {
                "id": m.id, "name": m.name, "normalized_name": normalized, "quote": m.quote,
                "status": m.document.status, "extraction": provenance(m.document.cache_key),
                "publication": {k: source.get(k) for k in ("id", "title", "url", "source", "published_at")},
                "claims": claims, "conflicts": conflicts,
            }

    @app.get("/persons")
    def persons(name: str = "") -> list[dict]:
        with factory() as db:
            return people(db, name)

    @app.get("/persons/{person_id}")
    def person_card(person_id: int) -> dict:
        with factory() as db:
            person = db.get(Person, person_id)
            if not person:
                raise HTTPException(404, "Карточка не найдена")
            return profile(db, person)

    return app


app = create_app()
