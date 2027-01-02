"""Check training examples before they are used for fine-tuning.

uv run python training/check_data.py training/data/train.jsonl
"""

import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from pydantic import BaseModel, ConfigDict

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from schemas.claim import ClaimRecord  # noqa: E402

EVAL_STORIES = Path(__file__).resolve().parents[1] / "eval" / "stories.jsonl"


class TrainingExample(BaseModel):
    """One story, the day it was sent, and the record the model should return."""

    model_config = ConfigDict(extra="forbid")

    id: str
    tags: list[str]
    submitted_on: date
    story: str
    record: ClaimRecord


def find_problems(example: TrainingExample) -> list[str]:
    """Return label mistakes that the schema alone cannot catch."""
    record = example.record
    problems = []
    if record.accident_date and record.accident_date > example.submitted_on:
        problems.append("accident_date is after submitted_on")
    if record.location and record.location not in example.story:
        problems.append("location is not copied from the story")
    for damaged in record.damaged_parts:
        if damaged.driver_words not in example.story:
            problems.append(f"driver_words not in the story: {damaged.driver_words}")
    if not record.description_summary.isascii():
        problems.append("description_summary is not in English")
    return problems


def load_examples(path: Path) -> list[TrainingExample]:
    """Read a JSONL file. Raises ValueError on any row that breaks the schema or a rule."""
    examples = []
    seen_ids = set()
    seen_stories = set() if path.resolve() == EVAL_STORIES else _eval_stories()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        row = json.loads(line)
        if "missing_fields" in row["record"]:
            raise ValueError(f"line {number}: missing_fields is computed by code")
        if set(row["record"]) != set(ClaimRecord.model_fields):
            raise ValueError(f"line {number}: write every field, with null for a missing one")
        example = TrainingExample.model_validate(row)
        problems = find_problems(example)
        if example.id in seen_ids:
            problems.append("repeated id")
        if example.story in seen_stories:
            problems.append("story is repeated, or is also in the evaluation set")
        if problems:
            raise ValueError(f"line {number} ({example.id}): {'; '.join(problems)}")
        seen_ids.add(example.id)
        seen_stories.add(example.story)
        examples.append(example)
    return examples


def _eval_stories() -> set[str]:
    if not EVAL_STORIES.exists():
        return set()
    lines = EVAL_STORIES.read_text(encoding="utf-8").splitlines()
    return {json.loads(line)["story"] for line in lines}


def print_balance(examples: list[TrainingExample]) -> None:
    """Show how often each value appears, so gaps are easy to see."""
    print(f"{len(examples)} examples passed")
    for field in ("accident_time", "accident_type", "other_party_involved", "injuries_reported"):
        counts = Counter(str(getattr(example.record, field)) for example in examples)
        print(f"{field}: {dict(counts.most_common())}")
    parts = Counter(str(d.part) for example in examples for d in example.record.damaged_parts)
    print(f"damaged_parts: {dict(parts.most_common())}")
    missing = Counter(name for example in examples for name in example.record.missing_fields)
    print(f"missing_fields: {dict(missing.most_common())}")


if __name__ == "__main__":
    print_balance(load_examples(Path(sys.argv[1])))
