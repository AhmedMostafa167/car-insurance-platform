# Findings and decisions

Newest first.

## 2027-01-02: candidate models for story to JSON

- Decision (Ahmed): compare five small models before fine-tuning any: Nile-Chat-4B, Jais-3-3.7B, Gemma 4 E4B, NileChat-3B and Karnak-6B. Nile-Chat-4B is the favourite to start from, because much of its training text is Egyptian audio and video transcripts.
- Method: the same plain prompt for all, no fine-tuning, on the 29 stories in `eval/stories.jsonl`. Jais also runs in its recommended long-thinking mode, to see if reasoning helps.
- How to run: `eval/compare_models.ipynb`. No results yet.
- Limit: 29 stories can only show large differences between models.

## 2027-01-02: test stories and two new values

- Decision (Ahmed): the 29 sample stories are good, and are the test set for comparing candidate models. They moved to `eval/stories.jsonl` and must never be used for training.
- `other_party_involved` gained `animal` and `road_hazard` (a hole, a speed bump, something lying on the road), because two of the 29 stories had no value that fits. Proposed by Claude, waiting for Ahmed's approval.

## 2026-12-31: claim record fields

Decision (Ahmed): the field rules for `ClaimRecord` in `src/schemas/claim.py`.

| Field | Type | Missing value |
|---|---|---|
| `accident_date` | date | None |
| `accident_time` | morning, afternoon, evening, night | None |
| `location` | text | None |
| `accident_type` | fixed list, including `other` | None |
| `damaged_parts` | list of {part from a fixed list including `unknown`, driver's own words} | empty list |
| `other_party_involved` | vehicle, person, property, animal, road_hazard, nobody | None |
| `injuries_reported` | true or false | None (false means the driver said nobody was hurt) |
| `injured_count` | whole number, 1 or more, only when `injuries_reported` is true | None (number unknown) |
| `description_summary` | one or two sentences for the adjuster | required |
| `missing_fields` | computed by code, never by the model | none: always computed |

Reasons:
- The LLM fills the record and receives its JSON schema, so a field the driver did not mention must be None, never a guess.
- Fields not in the schema are rejected.
- `missing_fields` lists `accident_date`, `location`, `accident_type`, `damaged_parts` and `injuries_reported` when they are missing. It is left out of the schema sent to the model.
- Workflow rules, such as blocking a claim without a date, do not belong in the schema.

Still to review: the lists of values for `accident_type` and the car parts were proposed by Claude and are waiting for Ahmed's approval.
