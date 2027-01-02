"""Compare candidate models on eval/stories.jsonl with one plain prompt and no fine-tuning.

python eval/compare_models.py run nile-chat-4b      needs a GPU, see compare_models.ipynb
python eval/compare_models.py report                scores every model that has results
"""

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, median
from typing import Annotated, Any

from pydantic import TypeAdapter, ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from schemas.claim import ClaimRecord  # noqa: E402
from training.check_data import EVAL_STORIES, TrainingExample, load_examples  # noqa: E402


@dataclass(frozen=True)
class Candidate:
    """A model to test, with the few settings that differ between models."""

    repo: str
    weights_gb: float
    max_new_tokens: int = 1024
    template_options: dict[str, Any] = field(default_factory=dict)
    trust_remote_code: bool = False


JAIS = "inception42/Jais-3-3.7B"
CANDIDATES = {
    "nile-chat-4b": Candidate("MBZUAI-Paris/Nile-Chat-4B", 7.8),
    # Jais cannot turn thinking off. "low" is its shortest, "high" is what its authors recommend.
    "jais-3-3.7b": Candidate(
        JAIS, 10.2, 2048, template_options={"reasoning_effort": "low"}, trust_remote_code=True
    ),
    "jais-3-3.7b-thinking": Candidate(
        JAIS, 10.2, 4096, template_options={"reasoning_effort": "high"}, trust_remote_code=True
    ),
    "gemma-4-e4b": Candidate(
        "google/gemma-4-E4B-it", 16.0, template_options={"enable_thinking": False}
    ),
    "nilechat-3b": Candidate("UBC-NLP/NileChat-3B", 6.8),
    "karnak-6b": Candidate("Applied-Innovation-Center/Karnak-6B-v1.0", 11.9),
}

PROMPT = """\
Read the accident story an Egyptian driver sent to their insurer and fill in the claim record.

Rules:
- Use null for anything the driver did not say, and an empty list for damaged_parts. Never guess.
- accident_date: work out words like "امبارح" or a weekday from the day the claim was sent. \
A weekday means the most recent one. A vague phrase like "من كام يوم" is null.
- accident_time: الصبح is morning; الضهر and العصر are afternoon; المغرب and العشا are evening; \
بالليل and الفجر are night. The time the driver found the damage is not the accident time.
- location and driver_words: copy the driver's Arabic words exactly.
- accident_type: if there were several impacts, the first one decides.
- damaged_parts: only the driver's own car, and only parts the driver named.
- description_summary: one or two sentences in English.

JSON schema of the record:
{schema}

The claim was sent on {submitted_on}.

Story:
{story}

Answer with the JSON object only."""

# description_summary is free text, so a person has to judge it.
SCORED_FIELDS = [name for name in ClaimRecord.model_fields if name != "description_summary"]
END_OF_THINKING = re.compile(r"</ifm\|think\w*>|<channel\|>")
INVALID = object()


def build_prompt(example: TrainingExample) -> str:
    return PROMPT.format(
        schema=json.dumps(ClaimRecord.model_json_schema(), ensure_ascii=False),
        submitted_on=example.submitted_on.strftime("%A %Y-%m-%d"),
        story=example.story,
    )


# ---------------------------------------------------------------- reading and scoring answers


def read_answer(text: str) -> dict[str, Any] | None:
    """Return the JSON object in a model's reply, or None if there isn't a complete one."""
    answer = END_OF_THINKING.split(text)[-1]
    start = answer.find("{")
    if start == -1:
        return None
    try:
        return json.JSONDecoder().raw_decode(answer[start:])[0]
    except json.JSONDecodeError:
        return None


def is_valid_record(answer: dict[str, Any] | None) -> bool:
    try:
        ClaimRecord.model_validate_json(json.dumps(answer))
    except ValidationError:
        return False
    return True


def read_field(name: str, answer: dict[str, Any]) -> Any:
    """Check one field alone, so one bad value doesn't hide the good ones."""
    info = ClaimRecord.model_fields[name]
    if name not in answer:
        return info.get_default(call_default_factory=True)
    try:
        adapter = TypeAdapter(Annotated[info.annotation, info])
        return adapter.validate_json(json.dumps(answer[name]))
    except ValidationError:
        return INVALID


def overlap(expected: list[str], got: list[str]) -> float:
    """F1: 1.0 if both lists hold the same items, lower for each missing or extra one."""
    if not expected and not got:
        return 1.0
    shared = sum((Counter(expected) & Counter(got)).values())
    return 2 * shared / (len(expected) + len(got))


def words(text: str) -> list[str]:
    """Split Arabic text into words, ignoring spelling variants that don't change the meaning."""
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text)  # short vowels and stretching
    text = text.translate(str.maketrans("أإآىة٠١٢٣٤٥٦٧٨٩", "ااايه0123456789"))
    return re.findall(r"\w+", text.lower())


def score_field(name: str, expected: Any, got: Any) -> float:
    """Return 0 to 1. Partial credit only for location and damaged_parts."""
    if got is INVALID:
        return 0.0
    if name == "location":
        return overlap(words(expected or ""), words(got or ""))
    if name == "damaged_parts":
        return overlap([d.part for d in expected], [d.part for d in got])
    return float(expected == got)


@dataclass
class ModelScore:
    """A model's scores. by_field and by_story are both in the order of the stories."""

    by_field: dict[str, list[float]]
    readable: float
    valid: float
    invented: float
    missed: float

    @property
    def by_story(self) -> list[float]:
        return [mean(scores) for scores in zip(*self.by_field.values(), strict=True)]

    @property
    def overall(self) -> float:
        return mean(self.by_story)


def score_answers(
    examples: list[TrainingExample], answers: list[dict[str, Any] | None]
) -> ModelScore:
    """Score one model. An answer that isn't JSON gets 0 on every field."""
    by_field: dict[str, list[float]] = {name: [] for name in SCORED_FIELDS}
    invented, missed = [], []
    for example, answer in zip(examples, answers, strict=True):
        for name in SCORED_FIELDS:
            if answer is None:
                by_field[name].append(0.0)
                continue
            expected, got = getattr(example.record, name), read_field(name, answer)
            by_field[name].append(score_field(name, expected, got))
            if expected in (None, []):
                invented.append(got not in (None, []))
            else:
                missed.append(got in (None, []))
    return ModelScore(
        by_field=by_field,
        readable=mean(answer is not None for answer in answers),
        valid=mean(is_valid_record(answer) for answer in answers),
        invented=mean(invented) if invented else 0.0,
        missed=mean(missed) if missed else 0.0,
    )


def gap_range(best: list[float], other: list[float], rounds: int = 5000) -> tuple[float, float]:
    """95% range for how far `other` is behind `best`, from resampling the stories."""
    rng = random.Random(0)
    gaps = [b - o for b, o in zip(best, other, strict=True)]
    means = sorted(mean(rng.choices(gaps, k=len(gaps))) for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds)]


# ---------------------------------------------------------------- results files and report


def prompt_id(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()[:12]


def load_results(path: Path, examples: list[TrainingExample]) -> dict[str, dict[str, Any]]:
    """Read saved replies by story id, skipping any made with an older prompt or story."""
    if not path.exists():
        return {}
    current = {example.id: prompt_id(build_prompt(example)) for example in examples}
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:  # the session stopped in the middle of a line
            continue
        if current.get(row["id"]) == row["prompt_id"]:
            rows[row["id"]] = row
    return rows


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def percent(value: float) -> str:
    return f"{value:.0%}"


def make_report(examples: list[TrainingExample], results_dir: Path) -> str:
    """Return the comparison as Markdown, and write each model's mistakes beside its results."""
    scores, notes, unfinished = {}, {}, []
    for name in CANDIDATES:
        rows = load_results(results_dir / f"{name}.jsonl", examples)
        if len(rows) < len(examples):
            unfinished.append(f"{name} ({len(rows)} of {len(examples)} stories)")
            continue
        ordered = [rows[example.id] for example in examples]
        answers = [read_answer(row["output"]) for row in ordered]
        scores[name] = score_answers(examples, answers)
        seconds = f"{median(row['seconds'] for row in ordered):.0f} s"
        notes[name] = seconds + (" (4-bit)" if ordered[0]["in_4bit"] else "")
        mistakes = make_mistakes(examples, ordered, answers)
        (results_dir / f"{name}-mistakes.md").write_text(mistakes, encoding="utf-8")

    missing = f"\nNot finished: {', '.join(unfinished)}.\n" if unfinished else ""
    if not scores:
        return f"# Candidate models\n{missing}"

    ranked = sorted(scores, key=lambda name: scores[name].overall, reverse=True)
    best = scores[ranked[0]]
    empty = score_answers(examples, [{} for _ in examples])
    summary = []
    for name in ranked:
        score = scores[name]
        low, high = gap_range(best.by_story, score.by_story)
        gap = "best score" if score is best else f"{low * 100:.0f} to {high * 100:.0f} points"
        if score is not best and low <= 0:
            gap += ", too close to call"
        summary.append(
            [name, percent(score.overall), gap, percent(score.readable), percent(score.valid)]
            + [percent(score.invented), percent(score.missed), notes[name]]
        )
    summary.append(["(always empty)", percent(empty.overall)] + [""] * 6)

    fields = [
        [name] + [percent(mean(scores[model].by_field[name])) for model in ranked]
        + [percent(mean(empty.by_field[name]))]
        for name in SCORED_FIELDS
    ]  # fmt: skip
    return f"""# Candidate models on {len(examples)} stories
{missing}
Same plain prompt for every model, no fine-tuning, always the most likely token.

{
        table(
            ["Model", "Score", "Behind the best by", "Gave JSON", "Valid record"]
            + ["Invented", "Missed", "Time per story"],
            summary,
        )
    }

- **Score**: average of the eight fields below. An answer that isn't JSON gets 0.
- **Behind the best by**: the 95% range. If it includes 0, these stories can't separate the two.
- **Valid record**: passes every `ClaimRecord` rule as it is. Forcing the JSON format fixes most failures.
- **Invented**: the driver didn't say it, but the model filled it in. **Missed** is the opposite.
- **(always empty)**: what a model would score by answering null to everything.

## Score per field

{table(["Field", *ranked, "(always empty)"], fields)}

`location` and `damaged_parts` give partial credit. The rest are right or wrong. `driver_words` and `description_summary` are not scored: read them in the `-mistakes.md` files.
"""  # noqa: E501


def make_mistakes(
    examples: list[TrainingExample],
    rows: list[dict[str, Any]],
    answers: list[dict[str, Any] | None],
) -> str:
    """List each story with the fields the model got wrong, for reading by hand."""
    parts = []
    for example, row, answer in zip(examples, rows, answers, strict=True):
        parts.append(f"## {example.id}\n\nSent {example.submitted_on:%A %Y-%m-%d}\n")
        parts.append(f"> {example.story}\n")
        if answer is None:
            reason = "not JSON" if row["finished"] else "cut off at the token limit"
            parts.append(f"No answer ({reason}):\n\n```\n{row['output'][-1500:]}\n```\n")
            continue
        expected = example.record.model_dump(mode="json")
        wrong = [
            [name, str(expected[name]), str(answer.get(name))]
            for name in SCORED_FIELDS
            if score_field(name, getattr(example.record, name), read_field(name, answer)) < 1
        ]
        parts.append(table(["Field", "Correct", "Model"], wrong) if wrong else "All correct")
        parts.append(f"\nSummary: {answer.get('description_summary')}\n")
    return "\n".join(parts)


# ---------------------------------------------------------------- running a model


def load_model(candidate: Candidate) -> tuple[Any, Any, bool]:
    """Load at 16-bit if the GPUs have room, otherwise at 4-bit. Returns tokenizer, model, 4-bit."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    gpus = [
        torch.cuda.get_device_properties(i).total_memory / 1e9
        for i in range(torch.cuda.device_count())
    ]
    needed = candidate.weights_gb + 2  # room for the prompt and the answer
    in_4bit = bool(gpus) and sum(gpus) < needed
    options: dict[str, Any] = {"trust_remote_code": candidate.trust_remote_code}
    if in_4bit:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        )
    if gpus:
        options["device_map"] = {"": 0} if in_4bit or gpus[0] >= needed else "auto"
    tokenizer = AutoTokenizer.from_pretrained(
        candidate.repo, trust_remote_code=candidate.trust_remote_code
    )
    # bfloat16, not float16: Gemma models overflow in float16.
    model = AutoModelForCausalLM.from_pretrained(candidate.repo, dtype=torch.bfloat16, **options)
    return tokenizer, model.eval(), in_4bit


def stop_tokens(tokenizer: Any, model: Any) -> list[int]:
    """Every token that ends a reply. Some models list only part of them in their settings."""
    configured = model.generation_config.eos_token_id
    ids = set(configured if isinstance(configured, list) else [configured])
    ids.add(tokenizer.eos_token_id)
    ids.add(tokenizer.get_vocab().get("<|im_end|>"))
    return sorted(ids - {None})


def run(name: str, examples: list[TrainingExample], results_dir: Path) -> None:
    """Ask one model about every story, saving each reply at once so a stopped run can resume."""
    path = results_dir / f"{name}.jsonl"
    done = load_results(path, examples)
    todo = [example for example in examples if example.id not in done]
    print(f"{name}: {len(done)} stories already done, {len(todo)} to go", flush=True)
    if not todo:
        return

    import torch
    from transformers import GenerationConfig

    candidate = CANDIDATES[name]
    tokenizer, model, in_4bit = load_model(candidate)
    stops = stop_tokens(tokenizer, model)
    # Replaces the model's own settings, which add sampling and repetition penalties.
    model.generation_config = GenerationConfig(
        do_sample=False,
        max_new_tokens=candidate.max_new_tokens,
        eos_token_id=stops,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stops[0],
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write("\n")  # in case the last run stopped in the middle of a line
        for number, example in enumerate(todo, start=1):
            prompt = build_prompt(example)
            inputs = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                **candidate.template_options,
            ).to(model.device)
            inputs.pop("token_type_ids", None)
            started = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(**inputs)
            reply = output[0, inputs["input_ids"].shape[1] :].tolist()
            finished = reply[-1] in stops
            row = {
                "id": example.id,
                "prompt_id": prompt_id(prompt),
                "output": tokenizer.decode(reply[:-1] if finished else reply),
                "finished": finished,
                "new_tokens": len(reply),
                "seconds": round(time.perf_counter() - started, 1),
                "in_4bit": in_4bit,
                "model_commit": getattr(model.config, "_commit_hash", None),
            }
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            file.flush()
            print(f"  {number}/{len(todo)} {example.id}: {row['seconds']} s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "report"])
    parser.add_argument("model", nargs="?", choices=list(CANDIDATES))
    parser.add_argument("--results", type=Path, default=ROOT / "eval" / "results")
    args = parser.parse_args()
    examples = load_examples(EVAL_STORIES)
    if args.command == "run":
        if args.model is None:
            parser.error("run needs a model")
        run(args.model, examples, args.results)
        return
    report = make_report(examples, args.results)
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
