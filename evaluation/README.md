# Manual evaluation

`annotations.json` is the human gold set and remaining template for 18 deliberately varied publications. Four documents are still incomplete. The selection includes a long registry and participant list, a near-reprint pair, multiple people and namesakes, English and Kazakh text, career changes, conflicting reports, prompt-injection examples, the engineer case, and an inflected mention. Selection tags describe why a document was chosen; they are not labels.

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

From the repository root, replay the tracked response cache to a clean database without a key or installed model, then score the hand labels:

```powershell
$env:DATABASE_URL = "sqlite:///data/evaluation.db"
$env:LLM_PROVIDER = "ollama"
$env:LLM_MODEL = "qwen3.5:4b"
$env:LLM_BASE_URL = "http://localhost:11434/v1"
$env:LLM_API_KEY = ""
$env:LLM_CACHE_ONLY = "true"
$env:LLM_REUSE_GROQ = "true"
$env:CACHE_DIR = "responses"
python -m backend.cli --offline --env-file .env.example
python -m evaluation.score --annotations evaluation/annotations.json --database data/evaluation.db
```

Only documents marked `complete: true` are scored. The current run validates all annotations with zero schema/source-quote errors and scores 14 complete documents; four are not yet reviewed. Mentions are paired by normalized literal name and source-quote location (exact quote first, then overlapping or nearest quote spans), because the annotator and model may choose different excerpts. Facts match exactly after Unicode NFKC, casefold, `ё`→`е`, whitespace collapse, and trimming surrounding punctuation. Kind, normalized value, company, period, and manually labeled actuality must agree. Relations additionally compare relation kind and the other participant by annotation identity when available, otherwise by literal name. Quotes are validated as exact source substrings but are not required to be the same selected excerpt when the expected semantic fields match. No fuzzy matching is used.

The report gives fact and relation precision/recall/F1, missing and extra facts, mention detection, unresolved/over-resolved mentions, and false-merge/false-split pairs among manually identified people. A gold `ambiguous` mention correctly left unresolved is counted separately. False splits require two resolved service IDs; unresolved records are reported separately. Contradictions are recorded for manual qualitative review and are not part of the numeric scorer. Results cover only selected completed publications and do not estimate corpus-wide quality.

## Recorded result

`results/baseline.json` freezes the pre-fix strict baseline. `results/final.json` records the comparable post-fix replay, exact annotation/scorer hashes, corpus counters, errors and comparison. Current strict fact counts are 3 TP, 24 FP and 62 FN (precision 11.1%, recall 4.6%, F1 6.5%). Relation counts are 1 TP, 0 FP and 6 FN (F1 25%). The 3 local relation experiments for p20/p25/p31 are deliberately kept in `responses/pilots/` and excluded from ordinary replay because none produced an accepted relation and their mention detection was lower. The pilot cache preserves model output and metadata; it is not a hand correction.

## Error analysis and candidate fixes

- On p06/p07, the extracted director wording and `unknown` actuality do not match the gold `director`/`current` record. Keep the title's literal surface, normalize the value separately, and set current actuality only from explicit source evidence.
- On p15, two broad biography values replace the gold's birth year, birthplace, qualification, coaching role and activity. Ask for these as separate typed claims and test each against an exact evidence span; never split or enrich them by copying the gold labels.
- On p08, one training/employment chronology is represented by several loosely typed claims and years. Preserve each career stage with its own period and employer, and reject a year-only claim unless its meaning is explicit.
- Only one of seven expected relations is accepted. p13 contains the one matched former-supervisor relation; p20's pilot assigned the subject as a relation participant, p25 omitted the target mention, and p31 returned role claims without a relation. Keep rejecting wrong-subject claims. A future prompt change should ask for each explicit participant pair/type/period and exact quote, with tests for each shape; it must not recover relations from co-occurrence.
- Three false-split pairs remain among manually identified business mentions while false merges are zero. Consider adding independent, source-backed career-period or shared-person evidence to resolution, while retaining the complete-link rule and refusing merges based only on name/company.

These are proposed future changes, not claims that the current implementation fixed the errors. The recorded result describes commit `b7be3ca`; any later implementation changes must be scored and recorded separately against the same annotations.
