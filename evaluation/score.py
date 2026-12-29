"""Compare a hand-completed evaluation template with one SQLite import."""
from __future__ import annotations

import argparse
import json
import sqlite3
import unicodedata
from datetime import date
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

from backend.cards import biography
from backend.evidence import timeline

RELATIONS = {
    "colleague", "colleagues", "coowner", "partner", "business_partners", "manager",
    "former_supervisor", "consults", "competitors", "same_board", "same_event",
}
# Human gold labels can be more specific than the service's extraction schema.
# Keep their original kind so unsupported distinctions count as extraction misses.
ANNOTATION_RELATION_KINDS = RELATIONS | {
    "business_partners", "colleagues", "former_supervisor", "consults", "competitors",
    "same_board", "same_event",
}
ANNOTATION_FACT_KINDS = {
    "role", "ownership", "work", "education", "event", "biography",
    "achievement", "activity", "affiliation", "birth_place", "birth_year",
    "employment", "patronymic", "qualification",
}
STATUSES = {"identified", "ambiguous", "irrelevant"}
ACTUALITY = {"current", "historical", "unknown"}
SEMANTIC_KIND = {"work": "work", "employment": "work"}
SEMANTIC_VALUE = {
    "role": {
        "директор компании": "директор",
        "company director": "director",
        "основал компанию": "основатель",
        "founder of the company": "founder",
        "основатель компании": "основатель",
    },
}


def norm(value: str | None) -> str:
    value = unicodedata.normalize("NFKC", value or "").casefold().replace("ё", "е")
    return " ".join(value.split()).strip(" \t\n.,:;\"'«»“”()[]{}")


def metrics(expected: Counter, predicted: Counter) -> dict:
    tp = sum((expected & predicted).values())
    fp = sum((predicted - expected).values())
    fn = sum((expected - predicted).values())
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    denominator = sum(expected.values()) + sum(predicted.values())
    f1 = 2 * tp / denominator if denominator else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def fact_key(row: dict) -> tuple:
    return (row["kind"], norm(row["value"]), norm(row.get("company")),
            norm(row.get("period")), row["actuality"])


def semantic_fact_key(row: dict) -> tuple:
    kind = SEMANTIC_KIND.get(row["kind"], row["kind"])
    value = norm(row["value"])
    value = SEMANTIC_VALUE.get(row["kind"], {}).get(value, value)
    return (kind, value, norm(row.get("company")), norm(row.get("period")), row["actuality"])


def relation_key(row: dict, aliases: dict[str, set[str]], expected: bool) -> tuple:
    target = relation_target(row, aliases, expected)
    return (row["kind"], target, norm(row.get("company")), norm(row.get("period")))


def relation_target(row: dict, aliases: dict[str, set[str]], expected: bool) -> tuple:
    target_id = row.get("person_identity_id") if expected else None
    target_name = row.get("person_name") if expected else row.get("person")
    normalized = norm(target_name)
    if expected:
        target = ("identity", target_id) if target_id else ("name", normalized)
    else:
        possible = aliases.get(normalized, set())
        target = ("identity", next(iter(possible))) if len(possible) == 1 else ("name", normalized)
    return target


def source_span(source: str, quote: str) -> tuple[int, int] | None:
    start = source.find(quote) if quote else -1
    return (start, start + len(quote)) if start >= 0 else None


def match_mention(gold: dict, candidates: list[dict], source: str) -> dict | None:
    """Pair by literal name and source location; annotator/model quote windows may differ."""
    named = [row for row in candidates if norm(row["name"]) == norm(gold["surface"])]
    if not named:
        return None
    exact = [row for row in named if row["quote"] == gold["quote"]]
    if exact:
        return exact[0]
    if len(named) == 1:
        return named[0]
    gold_span = source_span(source, gold["quote"])

    def rank(row: dict) -> tuple[int, int]:
        actual_span = source_span(source, row["quote"])
        if not gold_span or not actual_span:
            return (0, -10**12)
        overlap = max(0, min(gold_span[1], actual_span[1]) - max(gold_span[0], actual_span[0]))
        distance = abs((gold_span[0] + gold_span[1]) - (actual_span[0] + actual_span[1]))
        return overlap, -distance

    return max(named, key=rank)


def load_database(path: Path) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    with sqlite3.connect(path) as db:
        db.row_factory = sqlite3.Row
        docs = {r["id"]: json.loads(r["original"]) for r in db.execute("SELECT id, original FROM documents")}
        columns = {r["name"] for r in db.execute("PRAGMA table_info(claims)")}
        person_col = "person" if "person" in columns else "NULL AS person"
        rows = db.execute(f"""SELECT m.document_id,m.id,m.name,m.quote,m.person_id,
                                     c.kind,c.value,{person_col},c.company,c.period,c.quote AS claim_quote
                              FROM mentions m LEFT JOIN claims c ON c.mention_id=m.id
                              ORDER BY m.document_id,m.id,c.id""").fetchall()
    grouped: dict[str, dict[tuple[str, str], dict]] = defaultdict(dict)
    for r in rows:
        key = (r["name"], r["quote"])
        mention = grouped[r["document_id"]].setdefault(key, {
            "id": r["id"], "name": r["name"], "quote": r["quote"], "person_id": r["person_id"], "claims": []})
        if r["kind"]:
            mention["claims"].append({"kind": r["kind"], "value": r["value"], "person": r["person"],
                                       "company": r["company"], "period": r["period"], "quote": r["claim_quote"],
                                       "actuality": timeline(r["period"], r["claim_quote"], date.today())["actuality"]})
    for mentions in grouped.values():
        for mention in mentions.values():
            for value in biography(SimpleNamespace(name=mention["name"], quote=mention["quote"])):
                mention["claims"].append({"kind": "biography", "value": value, "person": None,
                                           "company": None, "period": None, "quote": mention["quote"],
                                           "actuality": "unknown"})
    return docs, {doc: list(mentions.values()) for doc, mentions in grouped.items()}


def validate_annotation(data: dict, docs: dict[str, dict]) -> list[dict]:
    errors = []
    identities = set()
    for document in data.get("annotations", []):
        doc_id = document.get("document_id")
        if doc_id not in docs:
            errors.append(f"unknown document_id: {doc_id}")
            continue
        source_text = docs[doc_id]["text"]
        for index, mention in enumerate(document.get("mentions", [])):
            where = f"{doc_id}.mentions[{index}]"
            if mention.get("status") not in STATUSES:
                errors.append(f"{where}: status must be one of {sorted(STATUSES)}")
            identity = mention.get("identity_id")
            if mention.get("status") == "identified":
                if not identity:
                    errors.append(f"{where}: identified mention needs identity_id")
                else:
                    identities.add(identity)
            elif identity is not None:
                errors.append(f"{where}: ambiguous/irrelevant mention must have null identity_id")
            if not mention.get("surface") or mention.get("surface") not in source_text:
                errors.append(f"{where}: surface must occur literally in publication text")
            if not mention.get("quote") or mention.get("quote") not in source_text:
                errors.append(f"{where}: quote must occur literally in publication text")
            for fact_index, fact in enumerate(mention.get("facts", [])):
                fact_where = f"{where}.facts[{fact_index}]"
                if fact.get("kind") not in ANNOTATION_FACT_KINDS:
                    errors.append(f"{fact_where}: unknown fact kind")
                if fact.get("actuality") not in ACTUALITY:
                    errors.append(f"{fact_where}: actuality must be current/historical/unknown")
                if not fact.get("value"):
                    errors.append(f"{fact_where}: value is required")
                if not fact.get("quote") or fact.get("quote") not in source_text:
                    errors.append(f"{fact_where}: quote must occur literally in publication text")
            for relation_index, rel in enumerate(mention.get("relations", [])):
                rel_where = f"{where}.relations[{relation_index}]"
                if rel.get("kind") not in ANNOTATION_RELATION_KINDS:
                    errors.append(f"{rel_where}: unknown relation kind")
                if not rel.get("person_name") or rel["person_name"] not in source_text:
                    errors.append(f"{rel_where}: person_name must be a literal name in the publication")
                if not rel.get("quote") or rel["quote"] not in source_text:
                    errors.append(f"{rel_where}: quote must occur literally in publication text")
                elif mention.get("surface") not in rel["quote"] or rel["person_name"] not in rel["quote"]:
                    errors.append(f"{rel_where}: quote must contain both participants")
                if rel.get("person_identity_id") and rel["person_identity_id"] not in identities:
                    # Identity declarations may appear later; checked again after the first pass below.
                    pass
    for document in data.get("annotations", []):
        for mention in document.get("mentions", []):
            for rel in mention.get("relations", []):
                identity = rel.get("person_identity_id")
                if identity and identity not in identities:
                    errors.append(f"{document['document_id']}: unknown relation person_identity_id {identity}")
    return errors


def evaluate(annotations: dict, docs: dict[str, dict], actual: dict[str, list[dict]]) -> dict:
    selected = [a for a in annotations.get("annotations", []) if a.get("complete") is True]
    aliases: dict[str, set[str]] = defaultdict(set)
    for document in selected:
        for mention in document.get("mentions", []):
            if mention.get("identity_id") and mention.get("surface"):
                aliases[norm(mention["surface"])].add(mention["identity_id"])

    expected_facts, predicted_facts = Counter(), Counter()
    semantic_expected_facts, semantic_predicted_facts = Counter(), Counter()
    expected_relations, predicted_relations = Counter(), Counter()
    expected_relation_participants, predicted_relation_participants = Counter(), Counter()
    expected_mentions, predicted_mentions = Counter(), Counter()
    identity_rows = []
    ambiguous = Counter()
    extra_claims = 0
    missed_facts = extra_facts = 0
    selected_ids = set()
    for document in selected:
        doc_id = document["document_id"]
        selected_ids.add(doc_id)
        candidates = list(actual.get(doc_id, []))
        used_actual: set[int] = set()
        for gold in document.get("mentions", []):
            found = match_mention(gold, [row for row in candidates if row["id"] not in used_actual],
                                  docs[doc_id]["text"])
            if found:
                used_actual.add(found["id"])
            expected_found = gold["status"] != "irrelevant"
            if expected_found:
                expected_mentions["mention"] += 1
            if found:
                predicted_mentions["mention"] += 1
            if expected_found and not found:
                ambiguous["missing_expected_mention"] += 1
            if gold["status"] == "ambiguous":
                ambiguous["expected"] += 1
                if not found:
                    ambiguous["missing"] += 1
                elif found["person_id"] is None:
                    ambiguous["correctly_unresolved"] += 1
                else:
                    ambiguous["over_resolved"] += 1
            if gold["status"] == "identified":
                identity_rows.append((gold["identity_id"], found["person_id"] if found else None))
                if not found or found["person_id"] is None:
                    ambiguous["identified_but_unresolved"] += 1

            scope = (doc_id, norm(gold["surface"]))
            want_facts = Counter((*scope, *fact_key(f)) for f in gold.get("facts", []))
            got_facts = Counter((*scope, *fact_key(c)) for c in (found["claims"] if found else [])
                                if c["kind"] not in RELATIONS)
            semantic_want = Counter((*scope, *semantic_fact_key(f)) for f in gold.get("facts", []))
            semantic_got = Counter((*scope, *semantic_fact_key(c))
                                   for c in (found["claims"] if found else []) if c["kind"] not in RELATIONS)
            expected_facts.update(want_facts)
            predicted_facts.update(got_facts)
            semantic_expected_facts.update(semantic_want)
            semantic_predicted_facts.update(semantic_got)
            missed_facts += sum((want_facts - got_facts).values())
            extra_facts += sum((got_facts - want_facts).values())
            extra_claims += sum((got_facts - want_facts).values())

            want_relations = Counter((*scope, *relation_key(r, aliases, True)) for r in gold.get("relations", []))
            got_relations = Counter((*scope, *relation_key(c, aliases, False)) for c in (found["claims"] if found else [])
                                    if c["kind"] in RELATIONS and c.get("person"))
            expected_relations.update(want_relations)
            predicted_relations.update(got_relations)
            expected_relation_participants.update(
                (*scope, r["kind"], relation_target(r, aliases, True)) for r in gold.get("relations", []))
            predicted_relation_participants.update(
                (*scope, c["kind"], relation_target(c, aliases, False))
                for c in (found["claims"] if found else []) if c["kind"] in RELATIONS and c.get("person"))
            extra_claims += sum((got_relations - want_relations).values())
        for row in actual.get(doc_id, []):
            if row["id"] not in used_actual:
                predicted_mentions["mention"] += 1
                extra_claims += len(row["claims"])
                extra_facts += sum(c["kind"] not in RELATIONS for c in row["claims"])
                scope = (doc_id, norm(row["name"]))
                predicted_facts.update((*scope, *fact_key(c)) for c in row["claims"] if c["kind"] not in RELATIONS)
                semantic_predicted_facts.update((*scope, *semantic_fact_key(c)) for c in row["claims"]
                                                if c["kind"] not in RELATIONS)
                predicted_relations.update((*scope, *relation_key(c, aliases, False)) for c in row["claims"]
                                           if c["kind"] in RELATIONS and c.get("person"))
                predicted_relation_participants.update(
                    (*scope, c["kind"], relation_target(c, aliases, False)) for c in row["claims"]
                    if c["kind"] in RELATIONS and c.get("person"))

    false_merges = false_splits = 0
    for i, (gold_a, actual_a) in enumerate(identity_rows):
        for gold_b, actual_b in identity_rows[i + 1:]:
            if actual_a is not None and actual_a == actual_b and gold_a != gold_b:
                false_merges += 1
            if actual_a is not None and actual_b is not None and actual_a != actual_b and gold_a == gold_b:
                false_splits += 1
    return {
        "annotated_documents": len(selected),
        "not_yet_reviewed_documents": sum(a.get("complete") is not True for a in annotations.get("annotations", [])),
        "fact_counts": {"expected": sum(expected_facts.values()), "extracted": sum(predicted_facts.values()),
                        "missed": missed_facts, "extra": extra_facts, **metrics(expected_facts, predicted_facts)},
        "semantic_fact_counts": {
            "expected": sum(semantic_expected_facts.values()),
            "extracted": sum(semantic_predicted_facts.values()),
            **metrics(semantic_expected_facts, semantic_predicted_facts),
            "rules": "Alias work/employment; director company/director; company director/director; founded company/founder. Keep company, period and actuality exact.",
        },
        "relation_counts": {"expected": sum(expected_relations.values()), "extracted": sum(predicted_relations.values()),
                            **metrics(expected_relations, predicted_relations)},
        "relation_kind_and_participant": {
            "expected": sum(expected_relation_participants.values()),
            "extracted": sum(predicted_relation_participants.values()),
            **metrics(expected_relation_participants, predicted_relation_participants),
            "note": "Diagnostic only; the strict relation metric also requires company and period to match.",
        },
        "mention_detection": metrics(expected_mentions, predicted_mentions),
        "identity": {"expected_identified_mentions": len(identity_rows),
                     "identified_but_unresolved": ambiguous["identified_but_unresolved"],
                     "false_merge_pairs": false_merges, "false_split_pairs": false_splits,
                     "identity_error_pairs_or_mentions": ambiguous["identified_but_unresolved"]
                     + ambiguous["over_resolved"] + false_merges + false_splits},
        "unresolved_mentions": dict(ambiguous),
        "extracted_unresolved_mentions": sum(row["person_id"] is None for doc_id in selected_ids
                                              for row in actual.get(doc_id, [])),
        "extra_claims": extra_claims,
        "scope": "Only complete=true manually annotated documents are scored.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("evaluation/annotations.json"))
    parser.add_argument("--database", type=Path, default=Path("data/publications.db"))
    args = parser.parse_args()
    if not args.annotations.exists() or not args.database.exists():
        parser.error("annotation file and SQLite database must both exist")
    annotations = json.loads(args.annotations.read_text(encoding="utf8"))
    docs, actual = load_database(args.database)
    errors = validate_annotation(annotations, docs)
    if errors:
        print(json.dumps({"annotation_errors": errors}, ensure_ascii=False, indent=2))
        raise SystemExit(2)
    print(json.dumps(evaluate(annotations, docs, actual), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
