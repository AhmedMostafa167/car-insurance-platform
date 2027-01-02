# Training data

Invented Egyptian Arabic accident stories with the correct `ClaimRecord`, for fine-tuning the small model that turns a story into JSON.

Status: the first 500 examples. The 29 stories Ahmed reviewed are the test set, in `eval/stories.jsonl`.

## Format

One JSON object per line:

| Key | Meaning |
|---|---|
| `id` | unique name of the example |
| `tags` | what the example teaches, for checking coverage; not shown to the model |
| `submitted_on` | the day the claim was sent; given to the model so it can resolve "yesterday" |
| `story` | the driver's words |
| `record` | the correct output: every `ClaimRecord` field except `missing_fields`, which code computes |

There is no prompt or chat format in the data, so it works with any model. A training script adds the model's own chat template.

## Labelling rules

- **Never guess.** Anything the driver did not say is null, or an empty list for `damaged_parts`.
- **accident_date:** resolve "امبارح", "من يومين" or a weekday from `submitted_on`. A weekday means the most recent one. "من كام يوم" is null.
- **accident_time:** the driver's word wins over the clock. الصبح is morning; الضهر and العصر are afternoon; المغرب and العشا are evening; بالليل and الفجر are night. The time the driver found the damage is not the accident time.
- **location** and **driver_words:** copied exactly from the story, spelling mistakes included.
- **accident_type:** the first impact decides. Use `other` if nothing fits, such as an animal, a hole, a falling load, or two cars touching while one reverses into the other's front or back.
- **damaged_parts:** only the driver's own car, and only parts they named. "من قدام اتبهدلت" names no part. Two parts get two entries, even if both have the same `part` value.
- **other_party_involved:** `vehicle` includes motorcycles, tuk-tuks, bicycles, carts and trams. `property` is something fixed, such as a pole or wall. `road_hazard` is a hole, a speed bump or something lying on the road. `nobody` only if the driver said no one else was there.
- **injuries_reported:** counts anyone in the accident. "أنا كويس" is false only if nobody else was involved. "الحمد لله" alone does not say that nobody was hurt.
- **description_summary:** one or two English sentences with only facts from the story.

## Keep separate from evaluation

Never copy a story from `eval/stories.jsonl` into this folder, or the eval score will look better than the model is. The checker rejects exact copies only. Before the first 500 were added, they were also compared by three-word phrases: the closest pair shares 17% of them.

## Check

```
uv run python training/check_data.py training/data/train.jsonl
```
