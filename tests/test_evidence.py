from datetime import date

from backend.evidence import assess, reprints, timeline
from test_resolution import app, add
from test_import import env, DOC, upload
from backend.models import Document

TODAY = date(2026, 1, 1)


def article(source, text, author=None, published=None):
    return dict(source=source, text=text, author=author, published_at=published, title="Бюллетень")


def fact(key, value="директор", period=None, kind="role"):
    return dict(document_id=key, value=value, company="Волна", period=period, kind=kind,
                quote=f"Лев Петров, {value} «Волна» {period or ''}")


def test_reprints_and_independence():
    text = "Доклад о работе общего собрания и назначении ответственных за подготовку годового отчёта."
    docs = {"a": article("Реестр", text), "b": article("Пресса", text),
            "c": article("Новости", text + " Подробнее.")}
    assert len(set(reprints(docs).values())) == 1
    links = [fact(k) for k in docs]
    assess(links, docs, TODAY)
    assert len(links[0]["independent_sources"]) == 1
    assert links[0]["reliability"] == "probable"
    docs["d"] = article("Вестник", "Собственное интервью с директором", "П. Иванов", "2021-01-03")
    links.append(fact("d"))
    assert not assess(links, docs, TODAY)
    assert all(f["reliability"] == "confirmed" for f in links)
    assert len(links) == 4


def test_disputed_shares():
    docs = {"a": article("Реестр", "Запись"), "b": article("Журнал", "Сведения")}
    links = [fact("a", "20%", "2020–2022", "ownership"),
             fact("b", "40%", "2021–2023", "ownership")]
    conflicts = assess(links, docs, TODAY)
    assert conflicts[0]["versions"] == links
    assert all(c["reliability"] == "disputed" for c in links)
    links[1]["period"] = "2024–2025"
    assert assess(links, docs, TODAY) == []


def test_roles_and_missing_date():
    docs = {"a": article("Газета", "Интервью"), "b": article("Пресса", "Отчёт")}
    links = [fact("a", "председатель совета директоров", "2010–2018"),
             fact("b", "независимый директор", "с 2019 года")]
    assert assess(links, docs, TODAY) == []
    assert links[0]["actuality"] == "historical"
    assert links[1]["actuality"] == "unknown"
    assert links[1]["end_year"] is None
    assert links[0]["reliability"] == "unverified"
    assert timeline(None, "Иван основал компанию в 2010 году", TODAY)["event_year"] == 2010
    assert timeline("с 2019 года по настоящее время", "", TODAY)["actuality"] == "current"


def test_older_upload_preserves_identity(app):
    client, factory = app
    add(factory, "z", "Иван Петров", "генеральный директор", extra="1980 года рождения в Караганде")
    first = client.get("/persons").json()[0]["id"]
    assert client.get(f"/persons/{first}").json()["mentions"][0]["confidence"] == "provisional"
    add(factory, "a", "Иван Петров", "генеральный директор", extra="1980 года рождения в Караганде. Встреча.")
    with factory() as db:
        for key, year in (("z", "2024"), ("a", "2008")):
            doc = db.get(Document, key)
            doc.original = dict(doc.original, published_at=year + "-02-01")
        db.commit()
    card = client.get(f"/persons/{first}").json()
    assert len(card["facts"]) == 2
    assert all(f["actuality"] == "unknown" for f in card["facts"])
    assert all(m["confidence"] == "high" for m in card["mentions"])


def test_foundation_years_and_author():
    docs = {"a": article("Новости", "Сводка", "Автор"),
            "b": article("Газета", "Интервью", "Автор")}
    links = [fact("a", "основал компанию в 2001 году"), fact("b", "основал компанию в 2003 году")]
    assert len(assess(links, docs, TODAY)) == 1
    assert links[0]["end_year"] is None
    links[1] = fact("b", links[0]["value"])
    assert not assess(links, docs, TODAY)
    assert len(links[0]["independent_sources"]) == 1


def test_provisional_director(app):
    client, factory = app
    add(factory, "only", "Иван Тестов", "директор", extra="1980 года рождения в Караганде")
    result = client.get("/persons").json()
    assert len(result) == 1
    card = client.get(f"/persons/{result[0]['id']}").json()
    assert card["mentions"][0]["confidence"] == "provisional"
    assert card["facts"][0]["reliability"] == "unverified"


def test_filtered_speaker_material(monkeypatch):
    import json
    from pathlib import Path
    from backend import config, llm
    from backend.schemas import Publication

    monkeypatch.setattr(config, "CACHE_ONLY", True)
    monkeypatch.setattr(config, "KEY", "")
    monkeypatch.setattr(config, "CACHE", Path("responses"))
    monkeypatch.setattr(config, "MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(config, "BASE_URL", "https://api.groq.com/openai/v1")
    row = json.loads(Path("documents.json").read_text(encoding="utf8"))[42]
    _, output = llm.extract(Publication.model_validate(row), llm.ChatProvider())
    assert len(output.mentions) == 1
    entry = output.mentions[0]
    assert row["text"].startswith(entry.quote)
    assert [claim.value for claim in entry.claims] == ["основатель"]
    assert llm.BLOCKED.search(next(line for line in row["text"].splitlines() if "обязательно" in line))


def test_incremental_api_reassesses_without_reextracting(env):
    import json

    client, stub, _ = env
    current = dict(DOC, id="new", source="Журнал", published_at="2024-01-01",
                   text="Лев Тестов, 1980 года рождения в Караганде, директор «Макет». Сегодня вышел отчёт.")
    older = dict(DOC, id="old", source="Газета", published_at="2015-03-01",
                 text="На собрании Лев Тестов, 1980 года рождения в Караганде, директор «Макет».")
    quote = "Лев Тестов, 1980 года рождения в Караганде, директор «Макет»."
    stub.answer = json.dumps({"mentions": [{"name": "Лев Тестов", "quote": quote,
                          "claims": [{"kind": "role", "company": "Макет", "value": "директор",
                                      "quote": quote}]}]})
    assert upload(client, current)["processed"] == 1
    pid = client.get("/persons").json()[0]["id"]
    assert client.get(f"/persons/{pid}").json()["facts"][0]["reliability"] == "unverified"
    assert upload(client, current, older)["skipped"] == 1
    assert upload(client, older, current)["skipped"] == 2
    assert stub.calls == 2
    facts = client.get(f"/persons/{pid}").json()["facts"]
    assert len(facts) == 2
    assert all(f["reliability"] == "confirmed" and len(f["witnesses"]) == 2 for f in facts)
    assert all(f["actuality"] == "unknown" for f in facts)
