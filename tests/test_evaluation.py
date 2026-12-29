from evaluation.score import RELATIONS, fact_key, norm, relation_key, relation_target, semantic_fact_key


def row(kind="employment", value="worked", company="Route Ltd", period="2020-2022",
        actuality="historical"):
    return dict(kind=kind, value=value, company=company, period=period, actuality=actuality)


def test_semantic_fact_aliases_only_equivalent_kinds_and_phrases():
    expected = row(kind="work", value="worked")
    predicted = row(kind="employment", value="worked")
    assert fact_key(expected) != fact_key(predicted)
    assert semantic_fact_key(expected) == semantic_fact_key(predicted)

    assert semantic_fact_key(row("role", "директор компании")) == semantic_fact_key(
        row("role", "директор"))
    assert semantic_fact_key(row("role", "директор", period="2020-2022")) != semantic_fact_key(
        row("role", "директор", period="2021-2023"))
    assert semantic_fact_key(row("role", "директор", company="Alpha")) != semantic_fact_key(
        row("role", "директор", company="Beta"))


def test_all_supported_relation_kinds_are_counted_as_relations():
    assert {"former_supervisor", "consults", "competitors", "same_board", "same_event",
            "business_partners"} <= RELATIONS


def test_relation_diagnostic_can_match_participants_while_strict_fields_differ():
    aliases = {norm("Виктор Лемешко"): {"viktor"}}
    expected = {"kind": "former_supervisor", "person_identity_id": "viktor",
                "person_name": "Виктор Лемешко", "company": "ТрансАлтын", "period": None}
    actual = {"kind": "former_supervisor", "person": "Виктор Лемешко",
              "company": None, "period": None}
    assert relation_target(expected, aliases, True) == relation_target(actual, aliases, False)
    assert relation_key(expected, aliases, True) != relation_key(actual, aliases, False)
