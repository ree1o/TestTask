from fastapi.testclient import TestClient
import pytest

from backend.api import create_app
from backend.db import database
from backend.models import Claim, Document, Mention
from backend.resolution import matches, resolve


@pytest.mark.parametrize(("left", "right"), [
    ("Тимур Ақжанов", "Akzhanov Timur"),
    ("Сергею Иванову", "Иванов Сергею"),
    ("Петров И. В.", "Иван Викторович Петров"),
    ("Тимур Ахметов", "Ахметав Тимур"),
    ("Алексей Иванович Петров", "Петрова Алексея Ивановича"),
])
def test_variants(left, right):
    assert matches(left, right)


@pytest.fixture
def app(tmp_path):
    factory = database(f"sqlite:///{tmp_path}/people.db")
    with TestClient(create_app(factory)) as client:
        yield client, factory


def add(factory, key, name, role, company="Озеро", extra=""):
    quote = f"{name} — {role} «{company}». {extra}"
    raw = dict(id=key, text=quote, title=key, source="test", url="https://test.example")
    with factory() as db:
        doc = Document(id=key, original=raw, status="done")
        claims = [Claim(kind="role", value=role, company=company, quote=quote)] if role else []
        db.add(Mention(document=doc, name=name, quote=quote, claims=claims))
        db.commit()
        resolve(db)


def test_namesakes_and_bridge(app):
    client, factory = app
    for key, middle in [("a", "Иванович"), ("b", "Сергеевич")]:
        add(factory, key, f"Илья {middle} Петров", "директор", extra="1980 года рождения")
    add(factory, "c", "Илья Петров", "директор", extra="1980 года рождения")
    found = client.get("/persons?name=Petrov").json()
    assert len(found) == 2
    pending = client.get("/mentions/unresolved").json()
    assert len(pending) == 1 and len(pending[0]["candidates"]) == 2
    for person in found:
        card = client.get(f"/persons/{person['id']}").json()
        assert len(card["mentions"]) == 1
        assert len(card["relations"]) == 1


def test_incremental_and_reverse(app):
    client, factory = app
    add(factory, "a", "И. Петров", "инженер")
    assert not client.get("/persons").json()
    add(factory, "b", "Иван Иванович Петров", "инженер")
    assert len(client.get("/mentions/unresolved").json()) == 1
    first = client.get("/persons").json()
    assert len(first) == 1
    add(factory, "c", "Иван Петров", "")
    assert len(client.get("/mentions/unresolved").json()) == 2
    assert client.get("/persons").json() == first


def test_order_and_replay(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from backend import config

    monkeypatch.setattr(config, "CACHE_ONLY", True)
    monkeypatch.setattr(config, "KEY", "")
    monkeypatch.setattr(config, "CACHE", Path("responses"))
    monkeypatch.setattr(config, "MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(config, "BASE_URL", "https://api.groq.com/openai/v1")
    docs = json.loads(Path("documents.json").read_text(encoding="utf8"))
    snapshots = []
    for index, items in enumerate([docs, docs[::-1]]):
        factory = database(f"sqlite:///{tmp_path}/order{index}.db")
        with TestClient(create_app(factory)) as client:
            def upload():
                return client.post("/import", files={"file": json.dumps(items)}).json()

            stats = upload()
            assert stats["processed"] + stats["partial"] > 0
            assert upload()["skipped"] == stats["processed"] + stats["partial"]
            persons = client.get("/persons").json()
            cards = [client.get(f"/persons/{person['id']}").json() for person in persons]
            for card in cards:
                for fact in card["facts"] + card["relations"]:
                    assert fact["quote"] in next(r["text"] for r in docs if r["id"] == fact["document_id"])
            snapshots.append(cards)
    assert snapshots[0] == snapshots[1]


def test_employer_year_alone(app):
    client, factory = app
    add(factory, "a", "Илья Петров", "юрист", extra="1980 года рождения")
    add(factory, "b", "Илья Петров", "тренер", extra="1980 года рождения")
    assert client.get("/persons").json() == []
    assert len(client.get("/mentions/unresolved").json()) == 2


def test_unique_engineer_signature_can_seed_provisional_card(app):
    import json
    from pathlib import Path

    client, factory = app
    row = json.loads((Path(__file__).parents[1] / "fixtures/publications.json").read_text(encoding="utf8"))[0]
    entry = json.loads((Path(__file__).parents[1] / "fixtures/response.json").read_text(encoding="utf8"))["mentions"][0]
    quote = entry["quote"]
    with factory() as db:
        doc = Document(id=row["id"], original=row, status="done")
        claim = Claim(**entry["claims"][0])
        db.add(Mention(document=doc, name=entry["name"], quote=quote, claims=[claim]))
        db.commit()
        resolve(db)
    people = client.get("/persons?name=" + entry["name"]).json()
    assert len(people) == 1
    card = client.get(f"/persons/{people[0]['id']}").json()
    assert card["mentions"][0]["confidence"] == "provisional"


def test_birth_year_and_career_history_seed_and_link_person(app):
    client, factory = app
    first = "Илья Петров, 1990 года рождения, начал стажёром в «Маршрут» и стал инженером там же."
    second = "Инженер Илья Петров, 1990 года рождения, работает в «Маршрут»."
    for key, quote, claims in [
        ("career-a", first, [
            Claim(kind="birth_year", value="1990", surface="1990 года рождения", quote=first),
            Claim(kind="role", value="стажёр", surface="стажёром", company="Маршрут", quote=first),
            Claim(kind="role", value="инженер", surface="инженером", company="Маршрут", quote=first),
        ]),
        ("career-b", second, [
            Claim(kind="birth_year", value="1990", surface="1990 года рождения", quote=second),
            Claim(kind="role", value="инженер", surface="Инженер", company="Маршрут", quote=second),
        ]),
    ]:
        with factory() as db:
            db.add(Mention(document=Document(id=key, original=dict(id=key, text=quote, title=key,
                         source="test", url="https://test.example"), status="done"),
                         name="Илья Петров", quote=quote, claims=claims))
            db.commit()
            resolve(db)
    people = client.get("/persons?name=Илья Петров").json()
    assert len(people) == 1
    profile = client.get(f"/persons/{people[0]['id']}").json()
    assert len(profile["mentions"]) == 2


def test_employment_claims_are_identity_evidence(app):
    """Employment rows contribute the same company/career evidence as role rows."""
    client, factory = app
    name = "Илья Петров"
    quote = "Илья Петров пришёл стажёром в «Маршрут». Сегодня он инженер в «Маршрут»."
    claims = [
        Claim(kind="employment", value="стажёром", surface="стажёром", company="Маршрут", quote=quote),
        Claim(kind="employment", value="инженер", surface="инженер", company="Маршрут", quote=quote),
    ]
    with factory() as db:
        doc = Document(id="employment-signature", original=dict(
            id="employment-signature", text=quote, title="test", source="test",
            url="https://test.example"), status="done")
        db.add(Mention(document=doc, name=name, quote=quote, claims=claims))
        db.commit()
        resolve(db)

    people = client.get("/persons?name=Илья Петров").json()
    assert len(people) == 1
    assert "Маршрут" in people[0]["signs"]
