import json
from pydantic import ValidationError
from sqlalchemy.orm import Session

from .llm import ExtractionError, Provider, extract
from .models import Claim, Document, Mention
from .resolution import resolve
from .schemas import Publication, Stats


def process(db: Session, item: dict, provider: Provider) -> str:
    doc = Publication.model_validate(item)
    existing = db.get(Document, doc.id)
    if existing and Publication.model_validate(existing.original) != doc:
        raise ExtractionError("id_conflict")
    if existing and existing.status in ("done", "partial"):
        return "skipped"

    record = existing or Document(id=doc.id, original=item)
    try:
        record.cache_key, result = extract(doc, provider)
    except (ExtractionError, OSError) as exc:
        record.status = "failed"
        record.error = str(exc) if isinstance(exc, ExtractionError) else "cache_io"
        db.add(record)
        db.commit()
        raise ExtractionError(record.error) from exc

    record.status = "partial" if result.issues else "done"
    record.error = json.dumps(result.issues) if result.issues else None
    db.add(record)
    for entry in result.mentions:
        db.add(Mention(document=record, name=entry.name, quote=entry.quote,
                       claims=[Claim(**claim.model_dump()) for claim in entry.claims]))
    db.commit()
    return "partial" if result.issues else "processed"


def import_batch(db: Session, items: list, provider: Provider) -> Stats:
    stats = Stats()
    for index, item in enumerate(items):
        try:
            status = process(db, item, provider)
            if status == "partial":
                stats.partial += 1
                issues = json.loads(db.get(Document, item["id"]).error)
                stats.rejected_claims += sum(issue["count"] for issue in issues)
                stats.errors.append({"index": index, "reason": "partial", "issues": issues})
            elif status == "skipped":
                stats.skipped += 1
            else:
                stats.processed += 1
        except Exception as exc:
            db.rollback()
            reason = "internal_error"
            if isinstance(exc, ValidationError):
                reason = "invalid_document"
            elif isinstance(exc, ExtractionError):
                reason = str(exc)
            stats.failed += 1
            stats.errors.append({"index": index, "reason": reason})
    if stats.processed or stats.partial:
        resolve(db)
    return stats
