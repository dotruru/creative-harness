# Creative Harness

A research repo. It holds one hypothesis about short-video attention (taste is accumulated exposure), the code that turns it into scores, and the tests that could show it is wrong. It is not a content generator: the generator build was removed in December 2026.

## Read first

- `README.md`: the hypothesis and where each test stands.
- `docs/framework.md`: the definitions, the hypotheses and what would count against each.
- `docs/evidence.md`: what published work supports, contradicts or leaves untested.
- `docs/research.md`: the background reading on familiarity, novelty and returning novelty. Consult it before searching again.
- `docs/study/`: the human experiment (Feed Accent), its preregistration draft and analysis scripts.

## Rules that are never broken

- No LLM produces the scores (step, nearby exposure, recent similarity, band fit). They come only from `harness/taste.py` (embeddings + numpy). In code, step is `novelty()` and nearby exposure is `familiarity()`.
- A score is frozen (code commit, model checkpoint, history rule) before it is joined to any outcome column. Splits are never random rows: by viewer for per-viewer tests, by creator and by time when the unit is the video. `docs/framework.md` gives the split for each test.
- A result is reported whichever way it comes out. A null result is written up with the same care as a positive one.
- A claim in the docs links to the page it came from, and says whether the full text or only the abstract was read. A step that is this project's own proposal says so.
- Attention-corpus data stays under `corpus/data/` (gitignored). Monid calls always send `maxCost: 0` and go through `harness/corpus/monid.py`, which enforces the free tier's limits. Never log in, use cookies or use the owner's accounts for collection. See `PRIVACY.md`.
- `python -m harness.corpus collect` runs every day from this checkout. Do not rename or move `harness/corpus/` without updating that job.

## How to work

- Test first: write the failing test, see it fail, implement, see it pass, commit.
- `HARNESS_FAKE=1` makes every Monid call return fixtures. All unit tests run in fake mode.
- Tests that download models are marked `@pytest.mark.slow`.
- Python 3.11+, virtualenv in `.venv`. Torch device: `mps` if available, else `cpu`.
- Secrets come from the environment or the macOS Keychain. Never commit keys.

## Owner context

The owner thinks in terms of taste, attention and audience psychology and wants technical choices grounded in published evidence. Explain trade-offs plainly. Push back if a request conflicts with the rules above.
