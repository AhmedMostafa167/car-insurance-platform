import json

import pytest

from eval import compare_models as cm
from schemas.claim import ClaimRecord
from training.check_data import EVAL_STORIES, load_examples

EXAMPLES = load_examples(EVAL_STORIES)


def correct_answer(example):
    return example.record.model_dump(mode="json", exclude={"missing_fields"})


def save_results(folder, model, answers, prompt_id=None):
    rows = [
        {
            "id": example.id,
            "prompt_id": prompt_id or cm.prompt_id(cm.build_prompt(example)),
            "output": answer,
            "finished": True,
            "seconds": 1.0,
            "in_4bit": False,
        }
        for example, answer in zip(EXAMPLES, answers, strict=True)
    ]
    text = "\n".join(json.dumps(row) for row in rows)
    (folder / f"{model}.jsonl").write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    "text",
    [
        '{"location": "x"}',
        'Here it is:\n```json\n{"location": "x"}\n```',
        '<ifm|think_faster>\nmaybe {"location": "y"}?</ifm|think_faster>{"location": "x"}',
    ],
)
def test_reads_the_answer_from_a_reply(text):
    assert cm.read_answer(text) == {"location": "x"}


@pytest.mark.parametrize("text", ["no json", '{"damaged_parts": [{"part": "hood"}'])
def test_an_incomplete_reply_has_no_answer(text):
    assert cm.read_answer(text) is None


def test_correct_answers_score_full_marks():
    score = cm.score_answers(EXAMPLES, [correct_answer(example) for example in EXAMPLES])
    assert (score.overall, score.valid, score.invented, score.missed) == (1, 1, 0, 0)


def test_one_bad_value_does_not_hide_the_good_fields():
    answer = correct_answer(EXAMPLES[0]) | {"accident_type": "crash", "missing_fields": []}
    score = cm.score_answers(EXAMPLES[:1], [answer])
    assert score.valid == 0
    assert score.by_field["accident_type"] == [0]
    assert score.by_field["accident_date"] == [1]


def test_a_reply_without_json_scores_zero():
    assert cm.score_answers(EXAMPLES[:1], [None]).overall == 0


def test_invented_and_missed_values_are_counted():
    empty = ClaimRecord(description_summary="x")
    example = EXAMPLES[0].model_copy(update={"record": empty})
    assert cm.score_answers([example], [{"location": "Cairo"}]).invented == 1 / 8
    assert cm.score_answers(EXAMPLES[:1], [{}]).missed == 1


def test_location_ignores_spelling_variants():
    assert cm.score_field("location", "قدام جامعة أسيوط", "قدام جامعه اسيوط") == 1
    assert 0 < cm.score_field("location", "قدام جامعة أسيوط", "أسيوط") < 1


def test_damaged_parts_lose_points_for_extra_and_missing_parts():
    def parts(*names):
        listed = [{"part": name, "driver_words": "x"} for name in names]
        return ClaimRecord(damaged_parts=listed, description_summary="x").damaged_parts

    assert cm.score_field("damaged_parts", parts("wheel", "wheel"), parts("wheel")) < 1
    assert cm.score_field("damaged_parts", parts("hood"), parts("hood", "roof")) < 1


def test_report_ranks_models_and_lists_unfinished_ones(tmp_path):
    save_results(tmp_path, "karnak-6b", [json.dumps(correct_answer(e)) for e in EXAMPLES])
    save_results(tmp_path, "nile-chat-4b", ["sorry"] * len(EXAMPLES))
    report = cm.make_report(EXAMPLES, tmp_path)
    assert report.index("| karnak-6b | 100% | best score") < report.index("| nile-chat-4b | 0%")
    assert "gemma-4-e4b (0 of 29 stories)" in report
    assert (tmp_path / "nile-chat-4b-mistakes.md").exists()


def test_replies_to_an_older_prompt_are_not_reused(tmp_path):
    save_results(tmp_path, "karnak-6b", ["{}"] * len(EXAMPLES), prompt_id="old")
    assert cm.load_results(tmp_path / "karnak-6b.jsonl", EXAMPLES) == {}
