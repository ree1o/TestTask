"""Derive evidence groups on read, keeping original witnesses intact."""
import re
from datetime import date
from itertools import combinations
from difflib import SequenceMatcher

from .resolution import organization


def words(value: str) -> str:
    return " ".join(re.findall(r"\w+", value.casefold().replace("ё", "е")))


def reprints(documents: dict) -> dict:
    texts = {k: words(v["text"]) for k, v in documents.items()}
    roots = {k: k for k in texts}
    for a, b in combinations(sorted(texts), 2):
        x, y = texts[a], texts[b]
        if x == y or (min(len(x), len(y)) >= 60 and
                      SequenceMatcher(None, x, y, autojunk=False).ratio() >= .87):
            low, high = sorted((roots[a], roots[b]))
            roots = {k: low if v == high else v for k, v in roots.items()}
    return roots


def timeline(period: str | None, quote: str, today: date) -> dict:
    raw = period or ""
    if not raw:
        span = re.search(r"\b(?:с |from )?\d{4}\s*(?:[-–—]| по | to )\s*\d{4}\b", quote, re.I)
        if span:
            raw = span[0]
    years = [int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", raw)]
    start = years[0] if years and re.search(r"^(?:с |since |from |\d{4}\s*[-–—])", raw, re.I) else None
    end = years[-1] if years and re.search(r"(?:по |до |until |[-–—]\s*)\d{4}", raw, re.I) else None
    event = next(iter(re.findall(r"(?:основал[аи]?|избран|назначен|founded)[^.!?\n]{0,65}?\b((?:19|20)\d{2})\b", quote, re.I)), None)
    status = "unknown"
    if (event and int(event) < today.year) or (end and end < today.year) or re.search(r"\b(?:бывший|ранее работал|former|покинул пост|ушёл с поста)\b", quote, re.I):
        status = "historical"
    elif (start and end and start <= today.year <= end) or re.search(r"по настоящее время|to present", raw, re.I):
        status = "current"
    return dict(start_year=start, end_year=end, event_year=int(event) if event else None, actuality=status)


def source_type(doc: dict) -> str:
    description = " ".join([doc["source"], doc.get("author") or "", doc["title"]]).casefold()
    if re.search("форум пользователей|слух|аноним|gossip|комментарии", description):
        return "weak"
    if re.search("реестр|registry|годовой отч[её]т|пресс-служба|пресс-релиз|annual report", description):
        return "primary"
    return "secondary"


def subject(f: dict) -> tuple:
    value = words(f["value"])
    if f["kind"] == "ownership" and "%" in f["value"]:
        amounts = re.findall(r"\d+(?:[.,]\d+)?\s*%", f["value"])
        if len(amounts) == 1:
            return "share", amounts[0].replace(" ", "").replace(",", ".")
    if f["kind"] == "role" and re.search(r"основал|основатель|founder of", value):
        return "founder", "founder"
    if f["kind"] == "role" and (value.startswith("runs ") or value in ("возглавляет", "генеральный директор")):
        return "role", "chief"
    return f["kind"], value


def incompatible(a: dict, b: dict) -> str | None:
    if not a["company"] or organization(a["company"]) != organization(b["company"] or ""):
        return None
    kind, value = subject(a)
    other, alternative = subject(b)
    if kind == other == "founder" and a["event_year"] and b["event_year"] and a["event_year"] != b["event_year"]:
        return "Указаны разные годы основания одной компании"
    if kind != other or value == alternative:
        return None
    if kind == "role" and {value, alternative} != {"председатель совета директоров", "независимый директор"}:
        return None
    if kind not in ("share", "role"):
        return None
    same = a["period"] and a["period"] == b["period"] and re.search(r"\d{4}", a["period"])
    overlap = all(c["start_year"] and c["end_year"] for c in (a, b)) and (
        max(a["start_year"], b["start_year"]) < min(a["end_year"], b["end_year"]))
    if same and re.fullmatch(r"(?:с |since |from )\d{4}(?: года)?", a["period"], re.I):
        same = False
    if same or overlap:
        return "Разные доли в одной компании за общий период" if kind == "share" else "Разные роли в одном совете за общий период"
    return None


def assess(links: list[dict], documents: dict, today: date) -> list[dict]:
    copies = reprints(documents)
    conflicts = []
    for i, f in enumerate(links):
        doc = documents[f["document_id"]]
        f.update(timeline(f["period"], f["quote"], today))
        f.update(source=doc["source"], author=doc.get("author"), published_at=doc.get("published_at"),
                 source_type=source_type(doc), reprint_group=copies[f["document_id"]], conflicts=[], index=i)
    for a, b in combinations(links, 2):
        reason = incompatible(a, b)
        if reason:
            a["conflicts"].append(b["index"])
            b["conflicts"].append(a["index"])
            conflicts.append(dict(reason=reason, versions=[a, b]))
    for f in links:
        matching = [c for c in links if subject(c) == subject(f)
                    and organization(c["company"] or "") == organization(f["company"] or "")
                    and c["period"] == f["period"] and c["event_year"] == f["event_year"]]
        used = set()
        sources = []
        for c in sorted(matching, key=lambda x: (x["source_type"] != "primary", x["document_id"])):
            markers = {("text", c["reprint_group"]), ("source", words(c["source"]))}
            if c["author"]:
                markers.add(("author", words(c["author"])))
            if c["source_type"] != "weak" and not markers & used:
                sources.append(c["document_id"])
            used.update(markers)
        reasons = [dict(primary="Первичный по признакам публикации", secondary="Вторичный источник",
                        weak="Анонимная или непроверенная площадка")[f["source_type"]],
                   "Автор указан" if f["author"] else "Автор неизвестен",
                   "Есть дата публикации" if f["published_at"] else "Дата публикации неизвестна",
                   f"Независимых свидетельств по эвристике: {len(sources)}"]
        if len({c["document_id"] for c in matching}) > len({c["reprint_group"] for c in matching}):
            reasons.append("Перепечатки учтены один раз")
        status = "unverified"
        if f["conflicts"]:
            status = "disputed"
            reasons.append("Есть несовместимая версия за тот же период")
        elif len(sources) >= 2:
            status = "confirmed"
        elif f["source_type"] == "primary" or (f["author"] and f["published_at"] and f["source_type"] != "weak"):
            status = "probable"
        f.update(reliability=status, reasons=reasons, independent_sources=sources,
                 witnesses=[dict(document_id=c["document_id"], url=c.get("url"), quote=c["quote"])
                            for c in matching])
    return conflicts
