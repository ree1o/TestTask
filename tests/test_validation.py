import json
from pathlib import Path


import pytest
from backend import llm
from test_import import DOC, ANSWER, env, upload


def test_partial(env):
    api, stub, factory = env
    stub.answer = ANSWER.replace("коллеги", "партнёры")
    stats = upload(api, DOC)
    assert stats["partial"] == stats["rejected_claims"] == 1
    assert stats["processed"] == 0
    assert upload(api, DOC)["skipped"] == 1
    assert len(api.get("/mentions/1").json()["claims"]) == 1


def test_binding():
    quote = "Иван Тестов выступил. Ян Пробин — инженер."
    raw = {"mentions": [{"name": "Иван Тестов", "quote": quote, "claims": [
        {"kind": "role", "value": "инженер", "quote": quote}]}]}
    result = llm.validate(json.dumps(raw), quote, quote)
    assert not result.mentions[0].claims
    assert result.issues[0]["reason"] == "wrong_subject"


def test_date():
    assert llm.supported("2024-05-03", "3 мая 2024 года")
    assert not llm.supported("2024-05-04", "3 мая 2024 года")


def test_normalized_profession_keeps_exact_inflected_evidence():
    case = json.loads((Path(__file__).parents[1] / "fixtures/validation_cases.json").read_text(encoding="utf8"))["normalized_profession"]
    claim = llm.Assertion(kind="role", value=case["value"], quote=case["quote"])
    llm.check_claim(case["name"], claim, case["quote"], case["quote"])


def test_company_context_requires_a_role_or_employment_link():
    source = "Компания «Маршрут» открыла центр. На церемонии выступил директор компании Иван Петров."
    quote = "На церемонии выступил директор компании Иван Петров."
    raw = {"mentions": [{"name": "Иван Петров", "quote": quote, "claims": [
        {"kind": "role", "value": "директор компании", "quote": quote}]}]}
    result = llm.validate(json.dumps(raw, ensure_ascii=False), source, source)
    claim = result.mentions[0].claims[0]
    assert claim.company == "Маршрут"
    assert claim.quote == source
    assert claim.quote in source

    unrelated = "Иван Петров — директор. Компания «Маршрут» объявила об открытии центра."
    quote = "Иван Петров — директор."
    raw["mentions"][0]["quote"] = quote
    raw["mentions"][0]["claims"] = [{"kind": "role", "value": "директор", "quote": quote}]
    result = llm.validate(json.dumps(raw, ensure_ascii=False), unrelated, unrelated)
    assert result.mentions[0].claims[0].company is None


def test_company_is_recovered_from_explicit_founder_apposition():
    quote = "Основатель и директор «Маршрут» Иван Петров рассказал о развитии компании."
    raw = {"mentions": [{"name": "Иван Петров", "quote": quote, "claims": [
        {"kind": "role", "value": "директор", "quote": quote}]}]}
    result = llm.validate(json.dumps(raw, ensure_ascii=False), quote, quote)
    assert result.mentions[0].claims[0].company == "Маршрут"


def test_first_person_interview_answers_keep_separate_exact_evidence():
    name = "Иван Петров"
    mention_quote = "Основатель компании «Маршрут» Иван Петров дал интервью."
    fact_quote = "— До этого я работал в «ТрансАлтын»."
    relation_quote = "— Моим руководителем был Виктор Лемешко."
    source = "\n".join((mention_quote, "— Где вы работали?", fact_quote, relation_quote))
    raw = {"mentions": [{"name": name, "quote": mention_quote, "claims": [
        {"kind": "employment", "value": "работал", "surface": "работал",
         "company": "ТрансАлтын", "quote": fact_quote},
        {"kind": "former_supervisor", "value": "former_supervisor",
         "surface": "руководителем был", "person": "Виктор Лемешко",
         "quote": relation_quote},
    ]}]}

    result = llm.validate(json.dumps(raw, ensure_ascii=False), source, source)
    assert [claim.kind for claim in result.mentions[0].claims] == ["employment", "former_supervisor"]
    assert result.mentions[0].claims[1].company == "ТрансАлтын"
    assert all(claim.quote in source for claim in result.mentions[0].claims)


def test_first_person_claim_without_attributed_interview_is_rejected():
    name = "Иван Петров"
    mention_quote = "Иван Петров посетил конференцию."
    fact_quote = "Я работал в «ТрансАлтын»."
    source = mention_quote + "\n" + fact_quote
    raw = {"mentions": [{"name": name, "quote": mention_quote, "claims": [
        {"kind": "employment", "value": "работал", "surface": "работал",
         "company": "ТрансАлтын", "quote": fact_quote}]}]}
    result = llm.validate(json.dumps(raw, ensure_ascii=False), source, source)
    assert result.mentions[0].claims == []
    assert result.issues[0]["reason"] == "wrong_subject"


def test_mislabeled_explicit_supervisor_role_is_structured_as_relation():
    name = "Иван Петров"
    mention_quote = "Иван Петров дал интервью."
    quote = "— Моим руководителем был Виктор Лемешко."
    source = mention_quote + "\n" + quote
    raw = {"mentions": [{"name": name, "quote": mention_quote, "claims": [
        {"kind": "role", "value": "руководил", "surface": "руководил",
         "quote": quote}]}]}
    result = llm.validate(json.dumps(raw, ensure_ascii=False), source, source)
    claim = result.mentions[0].claims[0]
    assert claim.kind == "former_supervisor"
    assert claim.person == "Виктор Лемешко"
    assert claim.surface == "руководителем был"


def test_structured_relation_and_legacy_cache_shape():
    row = json.loads((Path(__file__).parents[1] / "fixtures/response.json").read_text(encoding="utf8"))
    quote = row["mentions"][0]["claims"][1]["quote"]
    old = dict(row["mentions"][0]["claims"][1])
    old["value"] = old["person"]
    old.pop("person")
    result = llm.validate(json.dumps({"mentions": [{"name": "Лев Тестов", "quote": quote,
                                                     "claims": [old]}]}), quote, quote)
    claim = result.mentions[0].claims[0]
    assert claim.person == "Ян Пробин"
    assert claim.value == "colleague"
    assert claim.surface == "коллеги"


def test_relation_requires_both_people_and_explicit_relation():
    case = json.loads((Path(__file__).parents[1] / "fixtures/validation_cases.json").read_text(encoding="utf8"))["unproven_colleague"]
    quote = case["quote"]
    raw = {"mentions": [{"name": case["subject"], "quote": quote, "claims": [
        {"kind": "colleague", "value": case["value"], "person": case["person"], "quote": quote}]}]}
    result = llm.validate(json.dumps(raw), quote, quote)
    assert result.mentions[0].claims == []
    assert result.issues[0]["reason"] == "unsupported_relation"


def test_long_and_irrelevant(env):
    text = "Сведения о погоде.\n" * 350 + DOC["text"]
    parts = llm.fragments(text)
    assert "".join(parts) == text
    assert DOC["text"] in parts[-1]
    assert len(parts) > 1
    assert llm.validate(ANSWER, text, parts[-1]).mentions[0].claims
    assert len(llm.fragments("a" * 7000)) == 4
    assert llm.validate('{"mentions":[]}', text, text).mentions == []


def test_commands(env):
    client, stub, _ = env
    rows = json.loads(Path("documents.json").read_text(encoding="utf8"))
    for row in (rows[39], rows[42]):
        clean = "".join(line for line in row["text"].splitlines(True) if not llm.PRIVATE.search(line))
        assert clean.startswith(row["text"].splitlines()[0])
        assert clean == row["text"]
    assert "мастер-класс" in clean


def test_same_sentence_and_normalized_role():
    quote = "Ян Пробин работал директором, Лев Тестов работал инженером."
    claim = llm.Assertion(kind="role", value="директор", quote=quote)
    llm.check_claim("Ян Пробин", claim, quote, quote)
    with pytest.raises(llm.ExtractionError):
        llm.check_claim("Лев Тестов", claim, quote, quote)


def test_wrong_person_and_company_are_isolated():
    quote = "Лев Тестов — инженер «Макет». Ян Пробин — глава «Альфа»."
    raw = json.loads(ANSWER)
    entry = raw["mentions"][0]
    entry["quote"] = quote
    entry["claims"][0]["quote"] = quote
    entry["claims"][1] = {"kind": "role", "value": "глава", "quote": quote}
    entry["claims"].append({"kind": "work", "value": "инженер", "company": "Альфа", "quote": quote})
    entry["claims"].append({"kind": "partner", "value": "Ян Пробин", "quote": quote})
    result = llm.validate(json.dumps(raw), quote, quote)
    assert len(result.mentions[0].claims) == 1
    assert len(result.issues) == 3


def test_business_intention_does_not_establish_ownership():
    quote = "Иван Петров ушёл строить собственный бизнес."
    claim = llm.Assertion(kind="ownership", value="ушёл строить собственный бизнес", quote=quote)
    with pytest.raises(llm.ExtractionError, match="unsupported_ownership"):
        llm.check_claim("Иван Петров", claim, quote, quote)
