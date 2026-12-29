import json
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import joinedload

from .db import Base, sessions
from .llm import ChatProvider, Provider
from .models import Mention
from .schemas import Stats
from .services import import_batch


def create_app(factory=sessions, provider: Provider | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        engine = factory.kw["bind"]
        Base.metadata.create_all(engine)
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

    @app.get("/mentions/unresolved")
    def mentions(name: str = "") -> list[dict]:
        query = (select(Mention).where(Mention.person_id.is_(None))
                 .options(joinedload(Mention.document))
                 .order_by(Mention.document_id, Mention.id))
        with factory() as db:
            return [
                dict(id=m.id, name=m.name, quote=m.quote, source=m.document.original["source"])
                for m in db.scalars(query)
                if all(word in m.name.casefold() for word in name.casefold().split())
            ]

    @app.get("/mentions/{mention_id}")
    def card(mention_id: int) -> dict:
        with factory() as db:
            m = db.get(Mention, mention_id)
            if not m:
                raise HTTPException(404, "Упоминание не найдено")
            source = m.document.original
            return {
                "id": m.id, "name": m.name, "quote": m.quote,
                "status": m.document.status,
                "publication": {k: source.get(k) for k in ("id", "title", "url", "source", "published_at")},
                "claims": [
                    dict(id=c.id, kind=c.kind, value=c.value, company=c.company,
                         period=c.period, quote=c.quote, document_id=m.document_id)
                    for c in m.claims
                ],
            }

    return app


app = create_app()
