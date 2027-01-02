import json
from pathlib import Path

import pytest

from training.check_data import load_examples

ROOT = Path(__file__).parents[1]
DATA_FILES = [
    ROOT / "eval" / "stories.jsonl",
    *sorted((ROOT / "training" / "data").glob("*.jsonl")),
]


@pytest.fixture
def row():
    first_line = DATA_FILES[0].read_text(encoding="utf-8").splitlines()[0]
    example = json.loads(first_line)
    return {**example, "story": example["story"] + " شكرا."}


def write(tmp_path, *rows):
    path = tmp_path / "data.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


@pytest.mark.parametrize("path", DATA_FILES, ids=lambda path: path.name)
def test_data_files_pass_every_check(path):
    assert load_examples(path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("accident_date", "2027-12-31", "after submitted_on"),
        ("location", "مكان مش في القصة", "location is not copied"),
        ("description_summary", "حادثة", "not in English"),
        ("missing_fields", [], "computed by code"),
    ],
)
def test_wrong_label_fails(tmp_path, row, field, value, message):
    row["record"][field] = value

    with pytest.raises(ValueError, match=message):
        load_examples(write(tmp_path, row))


def test_repeated_story_fails(tmp_path, row):
    with pytest.raises(ValueError, match="story is repeated"):
        load_examples(write(tmp_path, row, {**row, "id": "another-id"}))
