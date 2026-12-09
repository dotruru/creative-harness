# Creative Harness

A Python engine that turns a brief + audience segment into one finished piece of content plus a full decision trace. Every creative option is scored for familiarity, novelty and returning novelty against reference media the audience has actually seen, judged by a multi-family critic panel, and shown in a static viewer.

## Read first

- `docs/design.md` — the spec. What to build and why.
- `docs/superpowers/plans/2026-11-28-creative-harness.md` — the build plan: 14 test-first tasks with exact interfaces. Follow it task by task.
- `docs/research.md` — the evidence behind each choice. Consult when a design question comes up; don't re-research what's already there.

## Rules that are never broken

- No LLM produces familiarity, novelty, returning novelty or band fit. Those come only from `harness/taste.py` (embeddings + numpy).
- The critic panel uses 3 vision models from families different from the planner's; every pair is judged in both orders; a flip is a tie.
- Every decision-tree option has a non-empty `reason`. Every kept or cut option has a `status_reason`.
- The budget cap in `brief.json` is checked before every paid call.
- JSON field names in the data contracts are fixed. Add fields, never rename.
- Scraped reference media stays under `runs/<run_id>/refs/` and is never published.
- Attention-corpus data stays under `corpus/data/` (gitignored). Monid calls always send `maxCost: 0` and go through `harness/corpus/monid.py`, which enforces the free tier's limits. Never log in, use cookies or use the owner's accounts for collection. See `PRIVACY.md`.

## How to work

- Test first for every task: write the failing test, see it fail, implement, see it pass, commit.
- `HARNESS_FAKE=1` makes every fal/LLM call return deterministic placeholders. All unit tests run in fake mode; real calls only in manual runs.
- Tests that download models are marked `@pytest.mark.slow`.
- Python 3.11+, virtualenv in `.venv`. Torch device: `mps` if available, else `cpu`.
- Secrets come from the environment (`FAL_KEY`), loaded from `.env`, which is gitignored. Never commit keys.
- Keep files small and single-purpose, as laid out in the plan's File Structure.
- Commit after each task with a `feat:` message.

## Owner context

The owner thinks in terms of taste, attention and audience psychology and wants technical choices grounded in published evidence (see `docs/research.md`). Explain trade-offs plainly. Push back if a request conflicts with the rules above.
