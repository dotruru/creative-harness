# Creative Harness

One hypothesis about what holds attention in short video, the code that turns it into numbers, and the tests that could show it is wrong.

> Taste is accumulated exposure: what grabs a viewer is a small step away from what they have seen, and the right size of step changes with how much they have seen.

I started it for the fal × 36 Labs hack. I didn't end up going, so it's now an open study.

## Status

Nothing is confirmed. The hypothesis has not been tested on data yet.

| Part | State |
| --- | --- |
| Hypothesis, definitions and what would count against it | Written: [`docs/framework.md`](docs/framework.md) |
| What published work says, for and against | Written: [`docs/evidence.md`](docs/evidence.md) |
| Scores: step, nearby exposure (`harness/taste.py`, `harness/embed.py`) | Built and unit-tested. Not yet checked against people |
| First test, on KuaiRand's 1.19 million random exposures | Designed. No code yet |
| Human experiment (Feed Accent: two age groups watch the same food videos in a test feed) | Protocol and preregistration drafted: [`docs/study/`](docs/study/). Not run |
| Attention corpus (`harness/corpus/`) | Collecting daily |

The content generator this repo began as (planner, model gateway, critic panel, decision trace) was removed in December 2026. Its last version is commit `e5d63c8`.

## The claims

| | Claim | What the literature says | How it gets tested |
| --- | --- | --- | --- |
| **H2** | The best step moves with how much the viewer has seen nearby | Mixed. No formal model has a fixed best step, and a ranker built on a moving one raised click-through by 2.75 points on 516,201 users (preprint). But that tests the ranker, not the curve, and the one direct lab test found no move (p = 0.38). The direction is disputed too: one survey says the step shrinks, two typicality studies say it grows | Does the peak of staying sit at a different step for low and high nearby exposure? |
| **H1** | The step is relative to the viewer | Supported in direction. Never tested with embeddings on random exposure | Does a viewer's own history predict better than someone else's? |
| **H5** | Repeats wear out | The strongest of the four, but only with category tags on recommender-chosen data. Watch ratio falls from about 0.75 to 0.60 as same-category videos pile up within an hour | Does similarity to the last 5 videos lower staying? |
| **H7** | The scores add prediction | No direct test exists | Do they beat a simple model trained on the same embedding with no history? |

Two things the evidence review changed:

- **The fixed sweet spot is now the rival, not the claim.** Across 20 studies the shape splits four ways. The one using this repo's formula found a straight line down.
- **Returning novelty is parked.** People do go back to media from their youth, but the effect follows their age, not what the content looks like.

## How it is measured

For a viewer and a video, against the videos that viewer was shown before:

- **Step** is 1 − cosine between the video and the mean of the history. `taste.novelty()`.
- **Nearby exposure** is the mean cosine to the 5 nearest videos in the history. `taste.familiarity()`.
- **Recent similarity** is the mean cosine to the last 5 videos in the session. Not built yet.
- **Staying** is watching for at least 3 seconds. **Watch ratio** is time watched divided by video length.

No LLM produces these numbers. They come from embeddings and numpy only.

Two known weaknesses, both stated in the framework:

- Step and nearby exposure both measure how dense the history is around the video. If they are too correlated in the data, H2 cannot be tested with them. That is Gate 1 of the first test.
- Embedding distance is a weak stand-in for what people find typical: ρ = 0.015 to 0.265 against human ratings in one 2024 preprint.

## The first test

[KuaiRand](https://kuairand.com/) is the only public short-video log found where some videos were shown at random: 1,186,059 exposures across 27,285 Kuaishou users. That matters. For the same users and videos, the mean watch ratio is 0.336 when the recommender picked the video and 0.133 when it was random.

The test, in the order it runs:

1. Make every choice on the 1,000-viewer version of the data (4.3 GB, fits on a laptop).
2. Check the gates there: captions cover the histories, the two scores are separable, the step range is covered, shuffled embeddings give nothing, and the sample is large enough to find a shift.
3. Freeze the code, the model and the score file. Post the file's hash.
4. Join the scores to watch time for the other viewers, once. This run needs the full version: about 50 GB of disk and caption embeddings for up to 32 million videos.
5. Report the result against the seven readings listed in the framework, whichever one it is.

Its main limit: KuaiRand has captions and no video frames. A result on captions is about topic and wording, not looks or sound.

## Run it

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev]'

HARNESS_FAKE=1 .venv/bin/pytest            # fast tests, no network
HARNESS_FAKE=1 .venv/bin/pytest -m slow    # downloads CLIP, DreamSim, DINOv2
```

## Attention corpus

`harness/corpus/` collects public TikTok video counts for the human study, once a day, through Monid (a scraping API, free tier only). It tracks views and likes against each creator's own median, which is a measure of reach and not of attention. The data stays on this machine. [`corpus/README.md`](corpus/README.md) has the commands and [`PRIVACY.md`](PRIVACY.md) covers what is kept and how to opt out.

## Read next

1. [`docs/framework.md`](docs/framework.md): the definitions, the hypotheses, the first test and its limits.
2. [`docs/evidence.md`](docs/evidence.md): each claim against the published work, with what was read in full and what only as an abstract.
3. [`docs/research.md`](docs/research.md): the earlier background reading on familiarity, novelty and returning novelty.
4. [`docs/study/`](docs/study/): the Feed Accent protocol, preregistration draft, consent text and analysis scripts.
