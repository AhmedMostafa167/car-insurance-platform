# Car insurance platform

Repo and folder name: `car-insurance-platform`.

A driver reports an accident with photos, an Egyptian Arabic voice note and a policy PDF. AI prepares the case, a human adjuster decides, then the garage repairs the car and is paid (simulated).

Current work, the first slice: written accident story -> one model call -> validated JSON claim record -> database. No agents, queue or photos yet.

Claim record fields: `accident_date`, `accident_time`, `location`, `accident_type`, `damaged_parts`, `other_party_involved`, `injuries_reported`, `description_summary`, `missing_fields`.

After this slice, add one technique at a time and measure it against the simple version.

## Architecture rules

API -> queue -> claim workflow (fixed code) -> model gateway and MCP servers -> storage. Tracing and evaluation cover all of it.

Workflow steps: 1 evidence, 2 investigate, 3 wait for the adjuster, 4 repair and pay once.

1. Only the workflow changes a claim's state.
2. Only the gateway talks to models.
3. Agents reach data only through their tools, and only return findings.
4. No payout without a human approval. Every step must be safe to retry.
5. Each insurer's data stays separate everywhere: database, files, search, cache, agent memory.

Investigation: damage runs first (fixed vision calls). Then, in parallel: coverage (agent, policy RAG), cost (mostly code), contradictions (agent, claim history).

States: submitted -> investigating -> investigated -> approved -> repair requested -> paid -> closed. Also rejected. Pauses that remember where to return: missing information, waiting for quota, payment failed.

## Budget

- Free API tiers. One small model is self-hosted later, for transcript to JSON.
- At most 10 model calls and 50,000 tokens per claim; about 800 full claim runs for the whole project.

## Layout

Based on mini-rag. Add other folders only when their part is built.

```
src/helpers/config.py                    settings from .env
src/schemas/claim.py
src/stores/llm/                          interface, factory, providers
src/controllers/EvidenceController.py
eval/stories.jsonl                       Egyptian Arabic stories + correct JSON
eval/run_eval.py                         score per field
tests/
docs/findings.md                         research and measurements, with dates and numbers
docs/decisions/                          one file per decision, from template.md
```

## Commands

Needs [uv](https://docs.astral.sh/uv/).

```
uv sync                  install everything
cp .env.example .env     then fill in the keys
uv run ruff check .      lint
uv run ruff format .     format
uv run pytest            tests (they cannot reach the internet)
```

GitHub runs the lint, format and test checks on every pull request. Add run and eval commands here as they appear.

## Code conventions

- Python 3.12+, dependencies with uv. Ruff with line length 100 (rules in `pyproject.toml`).
- Code under `src/` is imported from the top level, such as `from helpers.config import Settings`.
- Settings are typed in `src/helpers/config.py` and read from `.env`. Every setting has a line in `.env.example`.
- Tests cannot reach the internet (pytest-socket). Use fake model replies in reliability and load tests.
- Invented claims only, never real personal data: free tiers may train on what we send.
- API keys live in `.env`, never in git.
