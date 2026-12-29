import re
from datetime import date

from sqlalchemy import select
from .evidence import assess
from .llm import provenance
from sqlalchemy.orm import Session

from .models import Mention, Person, Resolution
from .resolution import organization, REL, employer, matches, founder_company


def biography(mention: Mention) -> list[str]:
    # Limit attribution to the directly named subject of the biographical sentence.
    prefix = re.escape(mention.name) + r"[., ]+"
    match = re.search(prefix + r"(?:[Рр]одил(?:ся|ась)|[Bb]orn) в \d{4} году в [А-ЯЁ][а-яё-]+", mention.quote)
    if not match:
        return []
    values = [match[0][len(mention.name):].strip("., ")]
    if re.match(r"\. (?:Мастер спорта|Тренер)", mention.quote[match.end():]):
        values.append(mention.quote[match.end()+2:].split(".")[0])
    return values


def display_name(rows: list[Mention]) -> str:
    # Prefer a full local spelling already present in an attributed quote.
    return min((m.name for m in rows), key=lambda n: (not re.search("[А-ЯЁ]", n), "." in n, -len(n), n))


def people(db: Session, name: str) -> list[dict]:
    result = []
    for person in db.scalars(select(Person).order_by(Person.name, Person.id)):
        rows = list(db.scalars(select(Mention).where(Mention.person_id == person.id)))
        if not any(matches(name, m.name, True) for m in rows):
            continue
        labels = sorted({v for m in rows for c in m.claims for v in (c.company, c.value) if v})
        labels = [v for m in rows for v in biography(m)] + labels
        labels = sorted(labels, key=lambda label: not bool(re.search("[А-ЯЁа-яё]", label)))
        result.append(dict(id=person.id, name=display_name(rows), signs=labels[:5]))
    return result


def profile(db: Session, person: Person) -> dict:
    rows = list(db.scalars(select(Mention).where(Mention.person_id == person.id)
                      .order_by(Mention.document_id, Mention.name)))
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
        for value in biography(m):
            links.append(dict(kind="biography", value=value, company=None, period=None,
                              document_id=m.document_id, quote=m.quote, url=publication["url"]))
        company = founder_company(m)
        if company and not any("основател" in c.value.casefold() for c in m.claims):
            links.append(dict(kind="role", value="основатель", company=company, period=None,
                              document_id=m.document_id, quote=m.quote, url=publication["url"]))
        for c in m.claims:
            links.append(dict(kind=c.kind, value=c.value, surface=c.surface, person=c.person, subject=m.name,
                              subject_person_id=m.person_id, company=employer(c) or (
                company if c.kind == "role" and ("основател" in c.value.casefold()
                or "директор" in c.value.casefold() and "независим" not in c.value.casefold()) else None),
                              period=c.period,
                              document_id=m.document_id, quote=c.quote, reliability=None, url=publication["url"]))
    conflicts = assess(links, documents, date.today())
    departures = [f for f in links if "покинул пост" in f["value"].casefold() and f["company"]]
    for old in departures:
        old["actuality"] = "historical"
        for new in links:
            if (new["company"] and organization(new["company"]) == organization(old["company"])
                    and "действующий директор" in new["quote"].casefold()
                    and new["value"].casefold() == "директор"
                    and old["published_at"] and new["published_at"] and old["published_at"] < new["published_at"]):
                conflicts.append(dict(reason="После ухода снова назван директором. Повторное назначение требует проверки.",
                                      versions=[old, new], potential=True))
    return dict(conflicts=conflicts, id=person.id, name=display_name(rows), mentions=evidence,
                facts=[c for c in links if c["kind"] not in REL],
                relations=[c for c in links if c["kind"] in REL or c["company"]])
