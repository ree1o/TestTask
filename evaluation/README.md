# Manual evaluation

`annotations.json` is an empty gold-label template for 18 deliberately varied publications. The selection includes a long registry and participant list, a near-reprint pair, multiple people and namesakes, English and Kazakh text, career changes, conflicting reports, prompt-injection examples, the engineer case, and an inflected mention. Selection tags describe why a document was chosen; they are not labels.

## Fill the template

Read the original publication in `documents.json`, not the service output. Enumerate every person-shaped mention, including mentions that are ambiguous or irrelevant to a business profile. Copy `surface` and `quote` literally from the source. Give each confirmed real person a stable annotation-local `identity_id` such as `person_a`; use the same value across the sample only when evidence supports identity. Use `ambiguous` when a person is named but identity cannot be resolved; use `irrelevant` when that mention should not produce a professional fact. Set `complete` to true only after reviewing the whole publication.

For each expected fact fill `kind`, normalized `value`, nullable `company` and `period`, `actuality` (`current`, `historical`, or `unknown`), and a literal `quote` that supports the subject and claim. Keep publication date separate from event or job period. Add company and person relations under `relations`: `kind`, exact `person_name`, optional `person_identity_id`, nullable `company`/`period`, and a quote containing both participants and the explicit relationship. If the named other person cannot be identified, leave `person_identity_id` null; do not invent an ID. Add a contradiction only when two incompatible versions have source-backed fact IDs and record the reason. Do not infer a partnership from co-occurrence.

The expected document shape is:

```json
{
  "document_id": "pXX",
  "complete": false,
  "mentions": [{
    "surface": "literal name from source",
    "quote": "exact source text",
    "status": "identified",
    "identity_id": "annotator-local-person-key",
    "facts": [{
      "fact_id": "fact_a",
      "kind": "role",
      "value": "normalized claim",
      "company": null,
      "period": null,
      "actuality": "unknown",
      "quote": "exact source evidence"
    }],
    "relations": []
  }],
  "contradictions": [],
  "annotator_notes": ""
}
```

This is a format example only; it is not a label for any publication. `selection_tags` remain untouched. Copy it into an entry only after human review.

Leave arrays empty only when the fully reviewed source has no item of that kind. Add annotator notes for uncertainty, not speculative facts. The checker rejects nonliteral annotated quotes and unknown IDs. Gold fact and relation kinds may be more specific than the service schema; they stay unchanged and are compared literally, so unsupported service distinctions become misses. A fact quote must be an exact source substring, but may use a pronoun or continue an interview passage without repeating the subject's name; the manually labeled mention supplies the subject link.

## Run scoring

From the repository root, after importing the corpus to SQLite:

```powershell
python -m evaluation.score --annotations evaluation/annotations.json --database data/publications.db
```

Only documents marked `complete: true` are scored. Before any complete annotation, metrics are null/zero-scope; no quality numbers are reported. Mentions are paired by normalized literal name and source-quote location (exact quote first, then overlapping or nearest quote spans), because the annotator and model may choose different excerpts. Facts match exactly after Unicode NFKC, casefold, `ё`→`е`, whitespace collapse, and trimming surrounding punctuation. Kind, normalized value, company, period, and manually labeled actuality must agree. Relations additionally compare relation kind and the other participant by annotation identity when available, otherwise by literal name. Quotes are validated as exact source substrings but are not required to be the same selected excerpt when the expected semantic fields match. No fuzzy matching is used.

The report gives fact and relation precision/recall/F1, missing and extra facts, mention detection, unresolved/over-resolved mentions, and false-merge/false-split pairs among manually identified people. A gold `ambiguous` mention correctly left unresolved is counted separately. False splits require two resolved service IDs; unresolved records are reported separately. Contradictions are recorded for manual qualitative review and are not part of the numeric scorer. Results cover only selected completed publications and do not estimate corpus-wide quality.
