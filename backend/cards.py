from datetime import date

from sqlalchemy import select
from .evidence import assess
from .llm import provenance
from sqlalchemy.orm import Session

from .models import Mention, Person, Resolution
from .resolution import REL, employer, matches


def people(db: Session, name: str) -> list[dict]:
    result = []
    for person in db.scalars(select(Person).order_by(Person.name, Person.id)):
        rows = list(db.scalars(select(Mention).where(Mention.person_id == person.id)))
        if not any(matches(name, m.name, True) for m in rows):
            continue
        labels = sorted({v for m in rows for c in m.claims for v in (c.company, c.value) if v})
        result.append(dict(id=person.id, name=person.name, signs=labels[:5]))
    return result


def profile(db: Session, person: Person) -> dict:
    rows = db.scalars(select(Mention).where(Mention.person_id == person.id)
                      .order_by(Mention.document_id, Mention.name))
    evidence = []
    links = []
    documents = {}
    for m in rows:
        publication = m.document.original
        documents[m.document_id] = publication
        evidence.append(dict(extraction=provenance(m.document.cache_key), name=m.name, quote=m.quote, document_id=m.document_id,
                             source=publication["source"], title=publication["title"],
                             url=publication["url"], published_at=publication.get("published_at"),
                             **db.get(Resolution, m.id).explanation))
        for c in m.claims:
            links.append(dict(kind=c.kind, value=c.value, company=employer(c), period=c.period,
                              document_id=m.document_id, quote=c.quote, reliability=None, url=publication["url"]))
    conflicts = assess(links, documents, date.today())
    return dict(conflicts=conflicts, id=person.id, name=person.name, mentions=evidence,
                facts=[c for c in links if c["kind"] not in REL],
                relations=[c for c in links if c["kind"] in REL or c["company"]])
