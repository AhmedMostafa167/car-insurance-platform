# Car insurance platform

Repo and folder name: `car-insurance-platform`.

A driver reports an accident with photos, an Egyptian Arabic voice note and a policy PDF. AI prepares the case, a human adjuster decides, then the garage repairs the car and is paid (simulated).

Status (2026-12-30): designed, nothing built. We are on the first slice.
Full design: https://claude.ai/artifact/S32jbYzLDkVCJizZDxbSwR (private; ask Ahmed for a section if you can't open it).

## How we work

This is a learning project. Ahmed researches, decides and builds; Claude guides, reviews and does the mundane work.

- Ahmed builds these by hand first: claim schema, LLM interface and providers, controllers, eval, and any tool that is new to them. Don't write or rewrite them unless asked. Explain, point to docs, give hints, and review what is written.
- Claude can do these when asked: project setup, config, boilerplate, repetitive edits, test data formatting, docs, git chores.
- If it isn't clear which kind a task is, ask before writing code.
- Don't settle an item under "Undecided". Help Ahmed research it, and compare options only when asked.
- When Ahmed shares a finding or a decision, add it to `docs/findings.md` with the date, the reason and any numbers, and update this file if it changes something here.
- Keep explanations simple, and ask for one small decision at a time.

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
- Use fake model replies in reliability and load tests. Ask before any run that makes more than a few real calls.
- Invented claims only, never real personal data: free tiers may train on what we send.
- Keep API keys in `.env`, never in git.

## First slice

Written accident story -> one model call -> validated JSON claim record -> database. No agents, queue or photos yet.

Claim record fields: `accident_date`, `accident_time`, `location`, `accident_type`, `damaged_parts`, `other_party_involved`, `injuries_reported`, `description_summary`, `missing_fields`.

Proposed layout, based on mini-rag. Add other folders only when their part is built.

```
src/helpers/config.py
src/schemas/claim.py
src/stores/llm/                          interface, factory, providers
src/controllers/EvidenceController.py
eval/stories.jsonl                       Egyptian Arabic stories + correct JSON
eval/run_eval.py                         score per field
docs/findings.md                         research and decisions
```

After this slice, add one technique at a time and measure it against the simple version.

## Undecided

For the first slice:
- which free API and model to call
- which database
- each field's type, allowed values, and whether it is required

Later:
- which small model to host, and whether on the laptop or Modal
- how the two agents are coordinated (LangGraph is the chosen framework)
- gateway interfaces and its rules for routing, fallback and quota
- tools for the queue, vector search, file storage, tracing and evaluation

## Commands

Needs [uv](https://docs.astral.sh/uv/).

```
uv sync                  install everything
cp .env.example .env     then fill in the keys
uv run ruff check .      lint
uv run ruff format .     format
uv run pytest            tests (they cannot reach the internet)
```

`eval/compare_models.ipynb` runs the candidate models on `eval/stories.jsonl` and scores them. It needs a GPU, so open it on Kaggle or Colab.

GitHub runs the lint, format and test checks on every pull request. Add run and eval commands here as they appear.
